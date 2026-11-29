// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { api } from "./api";

export interface CollectionInfo { active:string; resolved:string; collections:string[] }
export type CollectionPosition=[number,number,...number[]];
export interface CollectionPolygon { type:"Polygon";coordinates:CollectionPosition[][] }
export interface CollectionMultiPolygon { type:"MultiPolygon";coordinates:CollectionPosition[][][] }
export type CollectionGeometry=CollectionPolygon|CollectionMultiPolygon;
export interface CollectionRecord { id:string; collection?:string; geometry?:CollectionGeometry|null; path:string; src:string; filename:string; width:number|null; height:number|null; caption:string; acquired_start:string|null; acquired_end:string|null; payload:Record<string,unknown> }
export type CollectionFilterOperator="eq"|"contains"|"one_of"|"exists"|"missing"|"gt"|"gte"|"lt"|"lte"|"between";
export interface CollectionFilter { field:string; op:CollectionFilterOperator; value?:unknown }
export interface MetadataField { name:string; type:"string"|"number"|"date"|"boolean"; populated:number; missing:number; values?:string[]; truncated?:boolean; min?:number|string; max?:number|string }
export interface CollectionMediaAsset { id:string;label:string;roles:string[];media_type:string|null;byte_size:number|null;polarization:string|null;spectral_band:string|null;resolution_m:number|null }
export interface CollectionInspect { record:CollectionRecord; source:CollectionSourceInfo|null }
export interface CollectionSourceInfo { width:number;height:number;band_count:number;band_names:string[];dtypes:string[];nodata:number|null;crs:string|null;geo_bbox:number[]|null;tile_size:number;max_level:number;fingerprint:string|null;remote_rendered:boolean;native_values:boolean;tile_endpoint:string;pixel_endpoint:string;histogram_endpoint:string;download_endpoint:string;assets:CollectionMediaAsset[];selected_asset_id:string|null;preview_asset_id:string|null;default_inspection_asset_id:string|null }
export interface PixelInspect { x:number;y:number;values:Array<number|string>;nodata:boolean;lonlat:number[]|null }
export interface CollectionCornerPixels { topLeft:PixelInspect;topRight:PixelInspect;bottomRight:PixelInspect;bottomLeft:PixelInspect }
export type MediaCapabilityState="available"|"unavailable"|"unknown";
export interface BandHistogram { band:number;min:number;max:number;mean:number;stddev:number;counts:number[];edges:number[] }
export interface HistogramResponse { sampled:boolean;sample_size:number;value_kind:"native"|"display_rgb_uint8";channel_names:string[];bands:BandHistogram[] }
interface CollectionQueryResponse { records:CollectionRecord[];next_cursor:string|null;total:number|null;total_state:"exact"|"calculating"|"error";query_id:string|null;collection:string;slow_path?:boolean }

type ServiceCollection={name:string};
type ServiceRecord={id:string;collection:string;source_uri?:string|null;text?:string|null;metadata?:Record<string,unknown>;geometry?:unknown;acquired_at?:string|null};
type Browse={items:ServiceRecord[];next_cursor?:string|null;total:number};
type FieldList={items:{name:string;value_types:string[];populated:number;sample_values:unknown[];minimum?:number|string|null;maximum?:number|string|null;truncated?:boolean}[];total_records:number;truncated:boolean};
type ServiceMediaInspect={
  width:number;height:number;bands?:string[];mode?:string;
  band_count?:number;band_names?:string[];dtypes?:string[];nodata?:number|null;
  crs?:string|null;geo_bbox?:number[]|null;tile_size?:number;max_level?:number;
  fingerprint?:string|null;native_values?:boolean;
  assets?:Array<{id:string;label?:string;roles?:string[];role?:string;media_type?:string|null;byte_size?:number|null;polarization?:string|null;spectral_band?:string|null;resolution_m?:number|null}>;
  selected_asset_id?:string|null;preview_asset_id?:string|null;default_inspection_asset_id?:string|null;
};
type ServicePixel={x:number;y:number;value?:Array<number|string>;values?:Array<number|string>;nodata?:boolean;lonlat?:number[]|null};
type ServiceHistogram={
  bins?:number;channels?:string[];values?:number[][];
  value_kind:"native"|"display_rgb_uint8";sampled:boolean;sample_size?:number;
  channel_names?:string[];bands?:BandHistogram[];
};
let activeCollection="";

function recordPathId(id:string){const bytes=new TextEncoder().encode(id);let binary="";for(const byte of bytes)binary+=String.fromCharCode(byte);return `b64.${btoa(binary).replaceAll("+","-").replaceAll("/","_").replace(/=+$/g,"")}`}
function mediaBase(collection:string,id:string){return `/api/services/v1/media/records/${encodeURIComponent(collection)}/${recordPathId(id)}`}
function assetQuery(asset?:string|null){return asset?`&asset=${encodeURIComponent(asset)}`:""}
function geometry(value:unknown):CollectionGeometry|null {if(!value||typeof value!=="object")return null;const candidate=value as {type?:unknown;coordinates?:unknown};if(!Array.isArray(candidate.coordinates))return null;if(candidate.type==="Polygon")return{type:"Polygon",coordinates:candidate.coordinates as CollectionPosition[][]};if(candidate.type==="MultiPolygon")return{type:"MultiPolygon",coordinates:candidate.coordinates as CollectionPosition[][][]};return null}
function record(value:ServiceRecord):CollectionRecord { const source=value.source_uri??"";const metadata=value.metadata??{};const filename=typeof metadata.filename==="string"&&metadata.filename?metadata.filename:value.id.split("/").pop()||value.id;const mappedGeometry=geometry(value.geometry);return {id:value.id,collection:value.collection,geometry:mappedGeometry,path:value.id||source,src:`${mediaBase(value.collection,value.id)}/preview?max_width=480&max_height=260`,filename,width:null,height:null,caption:value.text??filename,acquired_start:value.acquired_at??null,acquired_end:value.acquired_at??null,payload:{...metadata,source_id:value.id,source_uri:value.source_uri,text:value.text,geometry:value.geometry,acquired_at:value.acquired_at}} }
function conditions(filters:CollectionFilter[]|undefined){
  const result:Record<string,unknown>={};
  for(const item of filters??[]){
    if(item.op==="eq"){result[item.field]=item.value;continue}
    if(item.op==="contains"){result[item.field]={contains:item.value};continue}
    if(item.op==="one_of"){result[item.field]={one_of:Array.isArray(item.value)?item.value:String(item.value??"").split(",").map(value=>value.trim()).filter(Boolean)};continue}
    const next=item.op==="exists"?{exists:true}:item.op==="missing"?{exists:false}:item.op==="between"&&Array.isArray(item.value)?{gte:item.value[0],lte:item.value[1]}:{[item.op]:item.value};
    const current=result[item.field];
    result[item.field]=current&&typeof current==="object"&&!Array.isArray(current)?{...current as Record<string,unknown>,...next}:next;
  }
  return result;
}
function bbox(geometry:unknown):number[]|null {const numbers:number[]=[];const visit=(value:unknown)=>{if(Array.isArray(value)){if(value.length>=2&&typeof value[0]==="number"&&typeof value[1]==="number")numbers.push(value[0],value[1]);else value.forEach(visit)}};if(geometry&&typeof geometry==="object")visit((geometry as {coordinates?:unknown}).coordinates);if(!numbers.length)return null;const xs=numbers.filter((_,index)=>index%2===0),ys=numbers.filter((_,index)=>index%2===1);return[Math.min(...xs),Math.min(...ys),Math.max(...xs),Math.max(...ys)]}
async function selected(){if(activeCollection)return activeCollection;const result=await api<{items:ServiceCollection[]}>("/v1/catalog/collections");activeCollection=result.items[0]?.name??"";return activeCollection}
function sourceInfo(collection:string,id:string,media:ServiceMediaInspect,asset?:string|null,fallbackGeometry?:unknown):CollectionSourceInfo {const base=mediaBase(collection,id);const names=media.band_names??media.bands??[];const mode=media.mode??"unknown";const assets=(media.assets??[]).map(item=>({id:item.id,label:item.label??item.id,roles:item.roles??(item.role?[item.role]:[]),media_type:item.media_type??null,byte_size:item.byte_size??null,polarization:item.polarization??null,spectral_band:item.spectral_band??null,resolution_m:item.resolution_m??null}));return{width:media.width,height:media.height,band_count:media.band_count??names.length,band_names:names,dtypes:media.dtypes??[mode],nodata:media.nodata??null,crs:media.crs??null,geo_bbox:media.geo_bbox??bbox(fallbackGeometry),tile_size:media.tile_size??256,max_level:media.max_level??Math.min(8,Math.max(0,Math.ceil(Math.log2(Math.max(media.width,media.height)/256)))),fingerprint:media.fingerprint??null,remote_rendered:false,native_values:media.native_values??false,tile_endpoint:`${base}/tiles`,pixel_endpoint:`${base}/pixel`,histogram_endpoint:`${base}/histogram`,download_endpoint:`${base}/download`,assets,selected_asset_id:media.selected_asset_id??asset??null,preview_asset_id:media.preview_asset_id??null,default_inspection_asset_id:media.default_inspection_asset_id??null}}
async function pixel(collection:string,id:string,x:number,y:number,asset?:string|null,signal?:AbortSignal):Promise<PixelInspect>{const result=await api<ServicePixel>(`/v1/media/records/${encodeURIComponent(collection)}/${recordPathId(id)}/pixel?x=${x}&y=${y}${assetQuery(asset)}`,{signal});return{x:result.x,y:result.y,values:result.values??result.value??[],nodata:result.nodata??false,lonlat:result.lonlat??null}}

export const collectionApi={
  async getCollectionBootstrap(limit=24){const [collection,list]=await Promise.all([selected(),api<{items:ServiceCollection[]}>("/v1/catalog/collections")]);const result=await api<Browse>("/v1/catalog/records",{method:"POST",body:JSON.stringify({collection,filters:{},limit,sort_by:"source_id",sort_order:"asc"})});return {active:collection,resolved:collection,collections:list.items.map(item=>item.name),records:result.items.map(record),next_cursor:result.next_cursor??null,total:result.total,default_sort:{field:"source_id",direction:"asc" as const}}},
  async setActiveCollection(name:string){activeCollection=name;return{active:name,resolved:name}},
  async refreshCollection(){return{collection:await selected(),refreshed:true}},
  async queryCollection(body:{query?:string;filters?:CollectionFilter[];sort?:{field:string;direction:"asc"|"desc"};limit?:number;cursor?:string|null;total_mode?:"sync"|"async"},signal?:AbortSignal):Promise<CollectionQueryResponse>{const collection=await selected();const result=await api<Browse>("/v1/catalog/records",{method:"POST",signal,body:JSON.stringify({collection,text:body.query?.trim()||undefined,filters:conditions(body.filters),cursor:body.cursor,limit:Math.max(1,Math.min(body.limit??24,500)),sort_by:body.sort?.field||"source_id",sort_order:body.sort?.direction??"asc"})});return{records:result.items.map(record),next_cursor:result.next_cursor??null,total:result.total,total_state:"exact",query_id:null,collection,slow_path:Boolean(body.query?.trim())}},
  async getCollectionQueryStatus(queryId:string):Promise<{query_id:string;total:number|null;total_state:"exact"|"calculating"|"error";error?:string}>{return{query_id:queryId,total:null,total_state:"error",error:"asynchronous totals are not exposed by the service"}},
  async getCollectionMetadataFields(){const collection=await selected();const result=await api<FieldList>(`/v1/catalog/collections/${encodeURIComponent(collection)}/metadata-fields`);return{fields:result.items.map(item=>{const samples=item.sample_values.map(String);const dateLike=samples.length>0&&samples.every(value=>!Number.isNaN(Date.parse(value)));return{name:item.name,type:(item.value_types.includes("int")||item.value_types.includes("float")?"number":item.value_types.includes("bool")?"boolean":dateLike?"date":"string") as MetadataField["type"],populated:item.populated,missing:Math.max(0,result.total_records-item.populated),values:samples,truncated:item.truncated??result.truncated,min:item.minimum??undefined,max:item.maximum??undefined}}),total:result.total_records}},
  async inspectCollectionRecord(id:string,asset?:string|null):Promise<CollectionInspect>{const collection=await selected();const encoded=recordPathId(id);const catalog=await api<ServiceRecord>(`/v1/catalog/collections/${encodeURIComponent(collection)}/records/${encoded}`);const mapped=record(catalog);let media:ServiceMediaInspect|null=null;try{media=await api<ServiceMediaInspect>(`/v1/media/records/${encodeURIComponent(collection)}/${encoded}/inspect${asset?`?asset=${encodeURIComponent(asset)}`:""}`)}catch(error){if(asset)throw error;/* Metadata inspection remains available when optional media is disabled. */}if(!media)return{record:mapped,source:null};mapped.width=media.width;mapped.height=media.height;return{record:mapped,source:sourceInfo(collection,id,media,asset,catalog.geometry)}},
  async getMediaCapability(signal?:AbortSignal):Promise<MediaCapabilityState>{try{const discovery=await api<{capabilities?:Array<{name:string;available:boolean}>}>("/v1/console/discovery",{signal});const media=discovery.capabilities?.find(capability=>capability.name==="media");return media?(media.available?"available":"unavailable"):"unknown"}catch(error){if(signal?.aborted)throw error;return"unknown"}},
  async inspectCollectionMedia(id:string,asset?:string|null,signal?:AbortSignal):Promise<CollectionSourceInfo>{const collection=await selected();const encoded=recordPathId(id);const media=await api<ServiceMediaInspect>(`/v1/media/records/${encodeURIComponent(collection)}/${encoded}/inspect${asset?`?asset=${encodeURIComponent(asset)}`:""}`,{signal});return sourceInfo(collection,id,media,asset)},
  async inspectCollectionPixel(id:string,x:number,y:number,asset?:string|null,signal?:AbortSignal){const collection=await selected();return pixel(collection,id,x,y,asset,signal)},
  async inspectCollectionCornerPixels(id:string,width:number,height:number,asset?:string|null,signal?:AbortSignal):Promise<CollectionCornerPixels>{const collection=await selected();const maxX=Math.max(0,Math.floor(width)-1),maxY=Math.max(0,Math.floor(height)-1);const [topLeft,topRight,bottomRight,bottomLeft]=await Promise.all([pixel(collection,id,0,0,asset,signal),pixel(collection,id,maxX,0,asset,signal),pixel(collection,id,maxX,maxY,asset,signal),pixel(collection,id,0,maxY,asset,signal)]);return{topLeft,topRight,bottomRight,bottomLeft}},
  collectionPreviewUrl(id:string,asset?:string|null,maxWidth=1024,maxHeight=1024){const width=Math.max(32,Math.min(Math.floor(maxWidth),1024)),height=Math.max(32,Math.min(Math.floor(maxHeight),1024));return `${mediaBase(activeCollection,id)}/preview?max_width=${width}&max_height=${height}${assetQuery(asset)}`},
  async getCollectionHistogram(id:string,bandsArg:string,asset?:string|null){const collection=await selected();const result=await api<ServiceHistogram>(`/v1/media/records/${encodeURIComponent(collection)}/${recordPathId(id)}/histogram?bins=64&bands=${encodeURIComponent(bandsArg)}${assetQuery(asset)}`);if(result.bands&&result.channel_names)return{sampled:result.sampled,sample_size:result.sample_size??0,value_kind:result.value_kind,channel_names:result.channel_names,bands:result.bands};const bins=result.bins??64;const values=result.values??[];const bands=values.map((counts,index)=>{const total=counts.reduce((sum,count)=>sum+count,0)||1;const centers=counts.map((_,bin)=>(bin+.5)*256/bins);const mean=counts.reduce((sum,count,bin)=>sum+count*centers[bin],0)/total;const variance=counts.reduce((sum,count,bin)=>sum+count*(centers[bin]-mean)**2,0)/total;return{band:index+1,min:0,max:255,mean,stddev:Math.sqrt(variance),counts,edges:Array.from({length:bins+1},(_,edge)=>edge*256/bins)}});return{sampled:result.sampled,sample_size:result.sample_size??values[0]?.reduce((sum,count)=>sum+count,0)??0,value_kind:result.value_kind,channel_names:result.channels??[],bands}},
  collectionDownloadUrl(id:string,asset?:string|null){return `${mediaBase(activeCollection,id)}/download${asset?`?asset=${encodeURIComponent(asset)}`:""}`},

};

export function isInspectorInteractiveTarget(target:EventTarget|null){return target instanceof Element&&Boolean(target.closest("input, textarea, select, button, [contenteditable='true']"))}
export function collectionMapLinks(bounds:number[]|null,cursor:PixelInspect|null){let lon:number|null=null,lat:number|null=null;if(cursor?.lonlat?.length===2)[lon,lat]=cursor.lonlat;else if(bounds?.length===4){lon=(bounds[0]+bounds[2])/2;lat=(bounds[1]+bounds[3])/2}if(lon==null||lat==null)return null;const span=bounds?Math.max(Math.abs(bounds[2]-bounds[0]),Math.abs(bounds[3]-bounds[1])):0;const zoom=Math.max(1,Math.min(21,span>0?Math.round(Math.log2(360/span)):18));const center=encodeURIComponent(`${lat},${lon}`);return{lon,lat,satellite:`https://www.google.com/maps/@?api=1&map_action=map&center=${center}&zoom=${zoom}&basemap=satellite`,street:`https://www.google.com/maps/@?api=1&map_action=pano&viewpoint=${center}`}}
