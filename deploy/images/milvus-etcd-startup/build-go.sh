#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail
export PATH=/work/downloads/go/bin:$PATH
export CC=gcc-12 CXX=g++-12 CGO_ENABLED=1 GOTOOLCHAIN=local
export GOCACHE=/work/cache GOMODCACHE=/work/gomod GOFLAGS=-buildvcs=false
export PKG_CONFIG_PATH=/work/pkgconfig
export CGO_CFLAGS="-I/work/headers/milvus-common-54cb8fe/include -I/work/headers/arrow-apache-arrow-17.0.0/cpp/src -I/work/headers/rocksdb-6.29.5/include -I/work/include -I/work/cuda/include"
export CGO_LDFLAGS="-L/milvus/lib -L/work/cuda/lib"
export LD_LIBRARY_PATH=/milvus/lib:/usr/local/cuda/lib64:/usr/lib
mkdir -p /work/cuda /work/include/librdkafka
if ! test -f /work/cuda/include/cuda_runtime.h; then tar -xJf /work/downloads/cuda_cudart.tar.xz --strip-components=1 -C /work/cuda; fi
cp /work/headers/librdkafka-2.6.1/src/*.h /work/include/librdkafka/
cat >/work/pkgconfig/milvus_core.pc <<'EOF'
Name: Milvus Core
Description: Exact pinned native C ABI
Version: 2.6.25
Libs: -L/milvus/lib -lmilvus_core
Cflags: -I/work/source/milvus-95ec6785266f284d4bfe9c0d7a56f5390243a6b1/internal/core/src
EOF
cat >/work/pkgconfig/milvus-storage.pc <<'EOF'
Name: Milvus Storage
Description: Exact pinned storage C ABI
Version: 1.0
Libs: -L/milvus/lib -lmilvus-storage
Cflags: -I/work/headers/milvus-storage-1f14008/cpp/include
EOF
cat >/work/pkgconfig/rdkafka.pc <<'EOF'
Name: librdkafka
Description: Pinned original runtime librdkafka
Version: 2.6.1
Libs: -L/milvus/lib -lrdkafka
Cflags: -I/work/include
EOF
cat >/work/pkgconfig/rocksdb.pc <<'EOF'
Name: rocksdb
Description: Exact pinned runtime RocksDB
Version: 6.29.5
Libs: -L/milvus/lib -lrocksdb
Cflags: -I/work/headers/rocksdb-6.29.5/include
EOF
if ! test -f /work/headers/jemalloc-5.2.1/include/jemalloc/jemalloc.h; then
    cd /work/headers/jemalloc-5.2.1
    ./configure --enable-prof --prefix=/work/jemalloc > /work/output/jemalloc-configure.log
fi
cat >/work/pkgconfig/jemalloc.pc <<'EOF'
Name: jemalloc
Description: Exact pinned runtime jemalloc
Version: 5.2.1
Libs: -L/milvus/lib -ljemalloc
Cflags: -I/work/headers/jemalloc-5.2.1/include
EOF
cd /work/source/milvus-95ec6785266f284d4bfe9c0d7a56f5390243a6b1
go version
(cd pkg && go test -race -cover -json ./util/etcd) > /work/output/etcd-tests.jsonl
(go test -race -json ./internal/util/sessionutil -run '^TestBackport') > /work/output/session-tests.jsonl
ldflags="-checklinkname=0 -r /milvus/lib:/usr/local/cuda/lib64 -X 'github.com/milvus-io/milvus/cmd/milvus.BuildTags=pkg/v2.6.25-gpu-geonemo-etcd-ready-v1' -X 'github.com/milvus-io/milvus/cmd/milvus.BuildTime=2026-10-31T00:00:00Z' -X 'github.com/milvus-io/milvus/cmd/milvus.GitCommit=95ec678526+53367+53290' -X 'github.com/milvus-io/milvus/cmd/milvus.GoVersion=go version go1.25.13 linux/amd64' -X 'github.com/milvus-io/milvus/cmd/milvus.MilvusVersion=2.6.25'"
go build -p 16 -pgo=configs/pgo/default.pgo -ldflags="$ldflags" -tags dynamic,sonic,with_jemalloc,bytedance_tango,cuda -o /work/output/milvus ./cmd/main.go
