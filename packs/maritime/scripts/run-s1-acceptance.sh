#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Protected release job. Creates only a uniquely named, private acceptance plane.
set -eu
umask 077
: "${CI_COMMIT_SHA:?}"
: "${CI_PIPELINE_ID:?}"
: "${CI_JOB_ID:?}"
: "${GEONEMO_S1_GPU_RESERVATION:?approved GPU reservation receipt is required}"
: "${GEONEMO_S1_ACCEPTANCE_S2_COLLECTION:?}"
: "${GEONEMO_S1_ACCEPTANCE_S2_RECORD_ID:?}"
: "${GEONEMO_S1_ACCEPTANCE_S2_INVENTORY:?}"
: "${GEONEMO_S1_ACCEPTANCE_S2_TREE:?}"

project="geonemo-services-s1-acceptance-${CI_PIPELINE_ID}-${CI_JOB_ID}"
# The toolkit stack and the overlays of the parts production lists, as production runs them.
compose_files=$(python3 deploy/compose_files.py --require production)
evidence_dir="artifacts/s1-acceptance"
mkdir -p "$evidence_dir"
worker_image=$(cat artifacts/s1/worker-digests.txt)
python3 packs/maritime/scripts/s1_release.py images --registry "$CI_REGISTRY_IMAGE" \
  --main-sha "$CI_COMMIT_SHA" --worker-image "$worker_image" --output "$evidence_dir/images.json"
cpu_image=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["images"]["services"])' "$evidence_dir/images.json")
platform_image=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["images"]["nemo-platform"])' "$evidence_dir/images.json")
python3 packs/maritime/scripts/s1_release.py guard --reservation "$GEONEMO_S1_GPU_RESERVATION" \
  --project "$project" --utility-image "$platform_image" --output "$evidence_dir/gpu-isolation.json"

# Check host listeners through a CPU-only image before creating any stack.
docker run --rm --network host --read-only --entrypoint python "$cpu_image" -c '
import socket
for port in (18000,18200,18432,18333,18334,18400,18606,18417,8765):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1",port))'

helper_image=docker.io/library/busybox@sha256:73aaf090f3d85aa34ee199857f03fa3a95c8ede2ffd4cc2cdb5b94e566b11662
registry_created=0
cleanup_registry() {
  [ "$registry_created" = 1 ] || return 0
  docker run --rm --network none --volume "$project-registry:/registry:nocopy" "$helper_image" \
    sh -c 'rm -f /registry/config.json'
}
cleanup_early() {
  code=$?
  trap - EXIT INT TERM
  cleanup_registry || true
  rm -f "$evidence_dir/stack.env"
  exit "$code"
}
trap cleanup_early EXIT INT TERM
for suffix in inputs evidence registry reference; do
  volume="${project}-${suffix}"
  if docker volume inspect "$volume" >/dev/null 2>&1; then
    echo "Refusing to reuse acceptance volume: $volume" >&2
    exit 1
  fi
  docker volume create --label "com.docker.compose.project=$project" "$volume" >/dev/null
  [ "$suffix" != registry ] || registry_created=1
  volume_user=1000
  [ "$suffix" != reference ] || volume_user=65532
  docker run --rm --network none --volume "$volume:/owned:nocopy" "$helper_image" \
    sh -c 'chown "$1:$1" /owned; chmod 0755 /owned' sh "$volume_user"
done
docker run --rm -i --network none --volume "$project-registry:/registry:nocopy" "$helper_image" \
  sh -c 'cat > /registry/config.json; chmod 0444 /registry/config.json' \
  < "${DOCKER_CONFIG:-$HOME/.docker}/config.json"

admin() {
  admin_name="$project-admin-$admin_counter"
  admin_counter=$((admin_counter + 1))
  docker run --name "$admin_name" --label "com.docker.compose.project=$project" \
    --network "$admin_network" --read-only --user 1000:1000 --cap-drop ALL \
    --security-opt no-new-privileges:true --memory 8g --cpus 4 --tmpfs /tmp:rw,size=1g \
    --volume "$project-inputs:/media:nocopy" --volume "$project-evidence:/out:nocopy" \
    --entrypoint python "$cpu_image" "$@"
}
admin_counter=0
admin_network=host
# Copy metadata through Docker, without assuming the runner checkout is host-visible.
seed_name="$project-evidence-seed"
docker create --name "$seed_name" --user 1000:1000 --volume "$project-evidence:/out:nocopy" \
  --entrypoint true "$cpu_image" >/dev/null
copy_evidence() {
  docker cp "$1" "$seed_name:/out/$2"
  docker run --rm --network none --volume "$project-evidence:/owned:nocopy" "$helper_image" \
    sh -c 'chown 1000:1000 "/owned/$1"; chmod 0600 "/owned/$1"' sh "$2"
}
copy_evidence "$evidence_dir/images.json" images.json
copy_evidence artifacts/s1/bundle.json bundle.json
copy_evidence artifacts/s1-skills/source-files.json skills-source-files.json
admin -c '
import hashlib,json
from pathlib import Path
expected=json.loads(Path("/out/skills-source-files.json").read_text())
root=Path("/app/skills")
actual={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
if expected.get("status")!="passed" or actual!=expected["files"]:
    raise SystemExit("deployed Skills catalog differs from the tested source")'

s1_record='sentinel:sentinel-1-grd:S1C_IW_GRDH_1SDV_20260809T022248_20260809T022313_008912_011ADB_7BFC_COG:2e3a2db6e40f9325f7a1543e190be8810967d3248fd38db121c52d5fc531f129'
source_api=${GEONEMO_S1_SOURCE_API:?set GEONEMO_S1_SOURCE_API to the Services API that holds the S1 source record}
admin /app/scripts/s1_release.py stage --source-api "$source_api" \
  --collection strait-most-recent-500gb --record-id "$s1_record" --root /media/0 \
  --inventory 2e3a2db6e40f9325f7a1543e190be8810967d3248fd38db121c52d5fc531f129 \
  --tree 6fd1cc10c5a8e4f5781b3858946eae334d671e70b9312a16427653a8cd25dffa \
  --output /out/s1-stage.json
admin /app/scripts/s1_release.py stage --source-api "$source_api" \
  --collection "$GEONEMO_S1_ACCEPTANCE_S2_COLLECTION" --record-id "$GEONEMO_S1_ACCEPTANCE_S2_RECORD_ID" \
  --root /media/1 --inventory "$GEONEMO_S1_ACCEPTANCE_S2_INVENTORY" \
  --tree "$GEONEMO_S1_ACCEPTANCE_S2_TREE" --output /out/s2-stage.json
# The admin container has no GPU device file; pass the UUID the guard checked above.
gpu_uuid=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["reservation"]["gpu_uuid"])' "$evidence_dir/gpu-isolation.json")
admin /app/scripts/s1_release.py configure --project "$project" --images /out/images.json \
  --stage /out/s1-stage.json --stage /out/s2-stage.json --media-volume "$project-inputs" \
  --docker-gid "$(stat -c %g /var/run/docker.sock)" --gpu-uuid "$gpu_uuid" --output /out/stack
docker cp "$admin_name:/out/stack/stack.env" "$evidence_dir/stack.env"
docker cp "$admin_name:/out/stack/stack.yml" "$evidence_dir/stack.yml"
compose() {
  # shellcheck disable=SC2086
  docker compose --project-name "$project" --env-file "$evidence_dir/stack.env" \
    $compose_files -f "$evidence_dir/stack.yml" "$@"
}

stop_gpu_work() {
  compose stop vessel-controller nemo-platform >/dev/null 2>&1 || true
  for id in $(docker ps -q --filter "label=com.docker.compose.project=$project"); do
    case "$(docker inspect --format '{{.Name}}' "$id")" in
      */"$project-reference") docker stop "$id" >/dev/null 2>&1 || true ;;
    esac
  done
  for id in $(docker ps -q --filter "label=nmp.nvidia.com/jobs_controller_instance_id=$project"); do
    if [ "$(docker inspect --format '{{ index .Config.Labels "nmp.nvidia.com/managed_by" }}' "$id")" = jobs-controller ]; then
      docker stop "$id" >/dev/null 2>&1 || true
    fi
  done
}

cleanup() {
  code=$?
  trap - EXIT INT TERM
  if [ "${renderer_fault_active:-0}" = 1 ]; then
    compose up -d --no-deps --force-recreate --wait services-api >/dev/null 2>&1 || true
  fi
  # Only this plane's controllers and workers are stopped; retain volumes and report.
  stop_gpu_work
  [ -z "${monitor_pid:-}" ] || kill "$monitor_pid" >/dev/null 2>&1 || true
  cleanup_registry || true
  # Never upload stack.env (credentials), raw inputs, or registry authentication.
  rm -f "$evidence_dir/stack.env"
  exit "$code"
}
trap cleanup EXIT INT TERM
compose config --quiet
compose up -d --wait postgres phoenix nemo-platform
compose --profile administration run --rm --no-deps database-admin geonemo-services database migrate
compose run --rm --no-deps --user root vessel-controller chown geonemo:geonemo /var/lib/geonemo-vessel-jobs
compose up -d --wait services-api services-mcp vessel-controller
admin_network="$project-backend"
for index in 0 1; do
  if [ "$index" = 0 ]; then stage=/out/s1-stage.json; else stage=/out/s2-stage.json; fi
  admin /app/scripts/s1_release.py register --stage "$stage" --media-prefix "$index" \
    --target-api http://services-api:8000 --project "$project" --output "/out/ingest-$index.json"
done
compose exec -T services-api python /app/scripts/preflight-vessel-products.py \
  --s1-collection strait-most-recent-500gb --s1-record-id "$s1_record" \
  --s2-collection "$GEONEMO_S1_ACCEPTANCE_S2_COLLECTION" --s2-record-id "$GEONEMO_S1_ACCEPTANCE_S2_RECORD_ID" \
  > "$evidence_dir/preflight.json"

# Verify continued isolation. Any overlap prevents publishing passed evidence.
(
  counter=0
  while :; do
    if ! python3 packs/maritime/scripts/s1_release.py guard --reservation "$GEONEMO_S1_GPU_RESERVATION" \
      --project "$project" --utility-image "$platform_image" --output "$evidence_dir/gpu-sample-$counter.json"; then
      touch "$evidence_dir/isolation-failed"
      stop_gpu_work
      exit 1
    fi
    counter=$((counter + 1))
    sleep 5
  done
) &
monitor_pid=$!

acceptance() {
  admin /app/scripts/s1_acceptance.py --api http://services-api:8000 --mcp http://services-mcp:8200/mcp \
    --project "$project" --images /out/images.json --s1-stage /out/s1-stage.json --s2-stage /out/s2-stage.json "$@"
}
acceptance --phase start --output /out/started.json
docker cp "$admin_name:/out/started.json" "$evidence_dir/started.json"
compact_run=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["id"].replace("-",""))' "$evidence_dir/started.json")
worker_name="geonemo-vsl-s1-$compact_run-1-detect-vessels"
worker_id=
for attempt in $(seq 1 120); do
  worker_id=$(docker ps --no-trunc -q --filter "name=^/$worker_name$")
  [ -z "$worker_id" ] || break
  sleep 5
done
test -n "$worker_id"
test "$(docker inspect --format '{{.HostConfig.NetworkMode}}' "$worker_id")" = none
compose restart vessel-controller
test "$(docker inspect --format '{{.Id}}' "$worker_name")" = "$worker_id"
python3 - "$evidence_dir/restart.json" "$worker_id" <<'PY'
import json,sys
with open(sys.argv[1],'x') as f:
    json.dump({'status':'passed','worker_id_before_after':sys.argv[2],'controller_restarted_in_flight':True},f)
PY
copy_evidence "$evidence_dir/restart.json" restart.json
acceptance --phase verify --restart /out/restart.json --output /out/acceptance
docker cp "$admin_name:/out/acceptance/workflow.json" "$evidence_dir/workflow.json"
source_change_run=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["checks"]["lifecycle"]["source_change"]["run_id"].replace("-",""))' "$evidence_dir/workflow.json")
source_change_job="geonemo-vsl-s1-$source_change_run-1"
test -z "$(docker ps -aq --filter "label=nmp.nvidia.com/job_id=$source_change_job")"
compose exec -T vessel-controller test ! -e "/var/lib/geonemo-vessel-jobs/jobs/default/$source_change_job"
admin -c 'import json; from pathlib import Path; p=Path("/out/acceptance/workflow.json"); w=json.loads(p.read_text()); w["checks"]["lifecycle"]["source_change"]["jobs_submitted"]=0; p.write_text(json.dumps(w,sort_keys=True)+"\n")'

# Exercise a missing renderer against an already succeeded run, then restore
# the exact original API configuration and verify its intact report cache.
python3 - "$evidence_dir/renderer-fault.yml" <<'PY'
import json,sys
with open(sys.argv[1],'x') as f:
    json.dump({'services':{'services-api':{'environment':{'GEONEMO_VESSEL_S1_REPORT_RENDERER_PATH':'/unavailable/renderer.py'}}}},f)
PY
renderer_fault_active=1
# shellcheck disable=SC2086
docker compose --project-name "$project" --env-file "$evidence_dir/stack.env" \
  $compose_files -f "$evidence_dir/stack.yml" -f "$evidence_dir/renderer-fault.yml" \
  up -d --no-deps --force-recreate --wait services-api
acceptance --phase renderer-fault --workflow /out/acceptance/workflow.json --output /out/renderer-fault.json
compose up -d --no-deps --force-recreate --wait services-api
renderer_fault_active=0
acceptance --phase renderer-recovered --workflow /out/acceptance/workflow.json --output /out/renderer-fault.json
# Jobs removes completed containers, but the controller's owned persistent
# job volume retains outputs for result recovery and release evidence.
compose cp "vessel-controller:/var/lib/geonemo-vessel-jobs/jobs/default/${worker_name%-detect-vessels}/output/runtime-metrics.json" \
  "$evidence_dir/runtime-metrics.json"
python3 - "$evidence_dir/runtime-metrics.json" "$evidence_dir/resources.json" <<'PY'
import json,sys
m=json.load(open(sys.argv[1]))
if not (0<m['elapsed_seconds']<=3600 and 0<m['peak_rss_bytes']<=32*1024**3 and m['cuda_device_count']==1 and m['peak_cuda_allocated_bytes']>0):
    raise SystemExit('Worker resources exceeded the accepted limits')
with open(sys.argv[2],'x') as f: json.dump({'status':'passed','worker_metrics':m},f)
PY
copy_evidence "$evidence_dir/resources.json" resources.json

python3 packs/maritime/scripts/s1_release.py guard --reservation "$GEONEMO_S1_GPU_RESERVATION" \
  --project "$project" --utility-image "$platform_image" --output "$evidence_dir/reference-gpu-isolation.json"
admin -c 'import shutil,os; shutil.copyfile("/out/s1-stage.json","/media/reference-stage.json"); os.chmod("/media/reference-stage.json",0o444)'
reference_name="$project-reference"
timeout 3600 docker run --name "$reference_name" --label "com.docker.compose.project=$project" \
  --network none --gpus device=4 --read-only --memory 32g --cpus 8 --cap-drop ALL \
  --security-opt no-new-privileges:true --tmpfs /tmp:rw,size=1g \
  --volume "$project-inputs:/media:ro,nocopy" --volume "$project-reference:/reference:nocopy" \
  --entrypoint python3 "$worker_image" -m geonemo_services.tools.vessel_detection.runtime_s1_reference \
  --stage /media/reference-stage.json --scratch /reference/scratch --output /reference/reference.json
docker cp "$reference_name:/reference/reference.json" "$evidence_dir/reference.json"
copy_evidence "$evidence_dir/reference.json" reference.json
kill "$monitor_pid"
wait "$monitor_pid" 2>/dev/null || true
monitor_pid=
test ! -f "$evidence_dir/isolation-failed"

python3 - "$evidence_dir/offline.json" <<'PY'
import json,os,sys
with open(sys.argv[1],'x') as f:
    json.dump({'status':'passed','main_sha':os.environ['CI_COMMIT_SHA'],'pipeline':os.environ['CI_PIPELINE_URL'],
      'required_jobs':['python_unit','python_lint','client_python311','python_packages','openapi_contract','compose_contract','skills_release_contract','console_validate','console_browser','container_smoke']},f)
PY
copy_evidence "$evidence_dir/offline.json" offline.json
copy_evidence "$evidence_dir/gpu-isolation.json" gpu-isolation.json

# Serve only report outputs, keeping source TIFFs and receipts outside the root.
docker run -d --name "$project-report" --label "com.docker.compose.project=$project" \
  --network host --read-only --user 1000:1000 --cap-drop ALL --security-opt no-new-privileges:true \
  --volume "$project-evidence:/out:ro,nocopy" --entrypoint python "$cpu_image" \
  -m http.server 8765 --bind 127.0.0.1 --directory /out/acceptance/local/report >/dev/null
curl --retry 5 --retry-connrefused --fail --silent --output /dev/null http://127.0.0.1:8765/report.html
admin_network=host
admin -c '
import hashlib,json,urllib.request
from pathlib import Path
p=Path("/out/acceptance/workflow.json"); w=json.loads(p.read_text()); checked=[]
for name in ("report.html","overview.png"):
    data=urllib.request.urlopen("http://127.0.0.1:8765/"+name).read()
    expected=Path("/out/acceptance/local/report")/name
    if hashlib.sha256(data).digest()!=hashlib.sha256(expected.read_bytes()).digest():
        raise SystemExit("served report differs from verified report")
    checked.append({"file":name,"sha256":hashlib.sha256(data).hexdigest()})
w["checks"]["local_report"]["served_artifacts"]=checked
p.write_text(json.dumps(w,sort_keys=True))'
acceptance --phase finalize --workflow /out/acceptance/workflow.json \
  --check offline=/out/offline.json --check gpu_isolation=/out/gpu-isolation.json --check bundle=/out/bundle.json \
  --check reference=/out/reference.json --check resources=/out/resources.json --output /out/acceptance/release-evidence.json
docker cp "$admin_name:/out/acceptance" "$evidence_dir/results"
docker cp "$admin_name:/out/s1-stage.json" "$evidence_dir/s1-stage.json"
docker cp "$admin_name:/out/s2-stage.json" "$evidence_dir/s2-stage.json"
echo "Verified local report: http://localhost:8765/report.html (SSH forwarding to the production host required)"
