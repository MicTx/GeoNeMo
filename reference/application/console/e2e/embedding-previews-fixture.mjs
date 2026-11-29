// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Synthetic imagery/metadata fixture; all browser requests still cross the BFF.
import { deflateSync } from 'node:zlib';

const space = `emb-${'c'.repeat(64)}`;
const product = 'S2A_EMBEDDING_PREVIEW.SAFE';
function crc32(bytes) {
  let crc = 0xffffffff;
  for (const value of bytes) { crc ^= value; for (let bit = 0; bit < 8; bit++) crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0); }
  return (crc ^ 0xffffffff) >>> 0;
}
function chunk(kind, body) {
  const name = Buffer.from(kind), length = Buffer.alloc(4), crc = Buffer.alloc(4);
  length.writeUInt32BE(body.length); crc.writeUInt32BE(crc32(Buffer.concat([name, body])));
  return Buffer.concat([length, name, body, crc]);
}
function tilePng() {
  const pixels = Buffer.alloc(256 * (256 * 3 + 1));
  for (let y = 0; y < 256; y++) for (let x = 0; x < 256; x++) {
    const index = y * (256 * 3 + 1) + 1 + x * 3;
    pixels[index] = x < 128 ? 220 : 30; pixels[index + 1] = y < 128 ? 160 : 70; pixels[index + 2] = x < 128 ? 30 : 210;
  }
  const header = Buffer.alloc(13); header.writeUInt32BE(256); header.writeUInt32BE(256, 4); header[8] = 8; header[9] = 2;
  return Buffer.concat([Buffer.from([137,80,78,71,13,10,26,10]), chunk('IHDR', header), chunk('IDAT', deflateSync(pixels)), chunk('IEND', Buffer.alloc(0))]);
}
const image = tilePng();
const inspection = { contract_version: '2.0', collection: 'imagery', record_id: 'preview-scene', width: 512, height: 512, mode: 'uint8', bands: ['R','G','B'], band_count: 3, band_names: ['R','G','B'], dtypes: ['uint8','uint8','uint8'], byte_size: image.length, tile_size: 256, max_level: 1, native_values: true, selected_asset_id: 'rgb', preview_asset_id: 'rgb', default_inspection_asset_id: 'rgb', assets: [{ id: 'rgb', label: 'Synthetic TCI', roles: ['inspection','preview'], byte_size: image.length, media_type: 'image/tiff', spectral_band: 'TCI', resolution_m: 10 }], georeferencing: { status: 'supported', method: 'affine_crs', crs: 'EPSG:32610' } };

export async function embeddingPreviewsFixture(request, response, url) {
  const corpus = url.pathname.match(/^\/v1\/retrieval\/corpora\/(preview-corpus|preview-denied-corpus)\/(summary|artifacts|snapshots)$/);
  const catalog = ['/v1/catalog/collections','/v1/catalog/search-page'].includes(url.pathname);
  const media = url.pathname.match(/^\/v1\/media\/records\/imagery\/([^/]+)\/(inspect|preview|pixel|tiles\/\d+\/\d+\/\d+)$/);
  if (!corpus && !catalog && !media) return false;
  const send = (status, value) => { response.writeHead(status, {'content-type':'application/json'}); response.end(JSON.stringify(value)); return true; };
  if (!(request.headers.cookie ?? '').includes('geonemo_session=offline-fixture')) return send(401,{detail:'sign-in required for source imagery'});
  if (catalog) {
    if (url.pathname.endsWith('/collections')) return send(200,{items:[{name:'imagery',record_count:1,status:'ready'}]});
    let raw=''; for await (const bytes of request) raw += bytes;
    const body=JSON.parse(raw || '{}');
    if (body.filters?.filename !== product || body.limit !== 2 || body.collection !== 'imagery') return send(422,{detail:'exact bounded source lookup required'});
    return send(200,{items:[{id:'preview-scene',collection:'imagery',metadata:{filename:product,cloud_fraction:.25}}],total:1,next_cursor:null});
  }
  if (corpus) {
    const [,id,kind]=corpus;
    if (kind === 'snapshots') return send(200,{items:[]});
    if (kind === 'summary') return send(200,{id,metadata:{display_name:'Offline L2A preview fixture',description:'Synthetic source preview fixture',tags:[]},membership:'fixed_release',revision:1,manifest_id:'preview-manifest',source_watermark:'preview-release',source_count:1,source_unit:'Parquet fragments',source_families:['dataset'],searchable_vectors:2,retained_vectors:2,expected_vectors:2,spaces:[{id:space,model:'Clay fixture',dimension:1024,metric:'squared_l2',dtype:'float32',output:'raw-cls',preparation_id:'recipe-1024',weights_digest:'fixture',searchable_vectors:2,retained_vectors:2,complete_sources:1,query_types:['artifact','vector'],profile_id:'profile-clay',max_results:240,encoding_enabled:false,score_kind:'negative_distance',filters_supported:false}],readiness:'ready',reason:'Offline publication',observed_at:1793720000,updated_at:null,last_scan_at:null,maintenance_paused:null,active_jobs:0,failed_jobs:0,activity_scope:'current_account',can_edit:true,can_maintain:false,can_generate:false,can_snapshot:false});
    return send(200,{items:[0,1].map(index=>({artifact_id:`preview-${index}`,representation_id:`representation-${index}`,space_id:space,recipe_id:'recipe-1024',source:id==='preview-denied-corpus'?{authority:'catalog',source_id:'["imagery","preview-denied"]',revision:'fixture',media_type:'image/tiff',metadata_json:'{}'}:{authority:'dataset',source_id:'["l2a","part.parquet"]',revision:'fixture',media_type:'application/vnd.apache.parquet',metadata_json:'{}'},locator:{product_name:product,chip_col:index*128,chip_row:0,chip_size:128,gsd:10,center_lat:37,center_lon:-120,sensing_time:'2026-09-11T16:07:01Z'},vector_digest:'a'.repeat(64),dtype:'float32',dimension:1024,origin:'external'}))});
  }
  let record=media[1]; if (record.startsWith('b64.')) record=Buffer.from(record.slice(4),'base64url').toString();
  if (record==='preview-denied') return send(403,{detail:'source access denied'});
  if (!['preview-scene','record-1'].includes(record)) return send(404,{detail:'source image unavailable'});
  if (media[2]==='inspect') return send(200,{...inspection,record_id:record});
  if (media[2]==='pixel') return send(200,{x:Number(url.searchParams.get('x')),y:Number(url.searchParams.get('y')),values:[220,160,30],value:[220,160,30],nodata:false,lonlat:[-120,37]});
  response.writeHead(200,{'content-type':'image/png'});response.end(image);return true;
}
