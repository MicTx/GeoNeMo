// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

"use client";

import { useLocale } from "@/components/locale-provider";
import { useEffect, useState } from "react";
import { ImageOff, Loader2 } from "lucide-react";
import { cn } from "@/lib/utils";

export interface ImageGridItem { id:string; src:string; caption:string }
interface Props { items:ImageGridItem[]; onClick?:(item:ImageGridItem)=>void; onToggle?:(item:ImageGridItem)=>void; selectionMode?:boolean; selectedIds?:Set<string>; columns?:string; empty?:string; maxConcurrent?:number }

function Card({item,selected,selectionMode,onClick,onToggle,shouldLoad,onSettled}:{item:ImageGridItem;selected:boolean;selectionMode:boolean;onClick?:Props["onClick"];onToggle?:Props["onToggle"];shouldLoad:boolean;onSettled:()=>void}){
  const { t } = useLocale();
  const [state,setState]=useState<"loading"|"loaded"|"error">("loading");
  return <figure onClick={selectionMode&&onToggle?()=>onToggle(item):onClick?()=>onClick(item):undefined} className={cn("relative overflow-hidden rounded-md border border-border",(onClick||(selectionMode&&onToggle))&&"cursor-pointer hover:border-ring",selected&&"ring-2 ring-ring")}>
    {selectionMode&&<input type="checkbox" checked={selected} onChange={()=>onToggle?.(item)} onClick={event=>event.stopPropagation()} aria-label={t("Select {p1}", { p1: item.caption })} className="absolute left-2 top-2 z-10 h-4 w-4 accent-primary"/>}
    <div className="relative h-32 w-full bg-muted">{state==="loading"&&<div className="absolute inset-0 z-10 flex items-center justify-center bg-muted" role="status" aria-label={t("Loading {p1}", { p1: item.caption })}><Loader2 className="h-5 w-5 animate-spin text-muted-foreground"/></div>}{state==="error"&&<div className="absolute inset-0 z-10 flex flex-col items-center justify-center gap-1 bg-muted text-muted-foreground"><ImageOff className="h-5 w-5"/><span className="text-[10px]">{t("Preview unavailable")}</span></div>}<img src={shouldLoad?item.src:undefined} alt={item.caption} className="h-full w-full object-contain" loading="lazy" decoding="async" fetchPriority="low" onLoad={()=>{if(state==="loading")onSettled();setState("loaded")}} onError={()=>{if(state==="loading")onSettled();setState("error")}}/></div>
    <figcaption className="truncate px-2 py-1 text-[11px] text-muted-foreground">{item.caption}</figcaption>
  </figure>;
}

export function ImageGrid({items,onClick,onToggle,selectionMode=false,selectedIds,columns="grid-cols-2 sm:grid-cols-3 lg:grid-cols-4",empty,maxConcurrent=6}:Props){
  const { t } = useLocale();
  if(!items.length)return <p className="py-8 text-center text-sm text-muted-foreground">{empty ?? t("Nothing to show.")}</p>;
  return <Queued key={items.slice(0,maxConcurrent).map(item=>item.id).join(":")} {...{items,onClick,onToggle,selectionMode,selectedIds,columns,maxConcurrent}}/>;
}
function Queued({items,onClick,onToggle,selectionMode,selectedIds,columns,maxConcurrent}:Required<Pick<Props,"items"|"selectionMode"|"columns"|"maxConcurrent">>&Pick<Props,"onClick"|"onToggle"|"selectedIds">){
  const [enabled,setEnabled]=useState(Math.min(maxConcurrent,items.length));const [settled,setSettled]=useState(0);
  useEffect(()=>{if(settled===enabled&&enabled<items.length)setEnabled(current=>Math.min(items.length,current+maxConcurrent))},[enabled,items.length,maxConcurrent,settled]);
  return <div className={cn("grid gap-2",columns)}>{items.map((item,index)=><Card key={item.id} item={item} selected={Boolean(selectedIds?.has(item.id))} selectionMode={selectionMode} onClick={onClick} onToggle={onToggle} shouldLoad={index<enabled} onSettled={()=>{setSettled(current=>current+1);setEnabled(current=>Math.min(items.length,current+1))}}/>)}</div>;
}
