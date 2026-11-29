// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { fireEvent,render,screen,waitFor } from "@testing-library/react";
import { beforeEach,describe,expect,it,vi } from "vitest";
import { collectionApi } from "@/lib/collection-adapter";
import type { CollectionInspect,CollectionRecord } from "@/lib/collection-adapter";
import CatalogPage from "./page";

vi.mock("@/lib/collection-adapter",()=>({collectionApi:{getCollectionBootstrap:vi.fn(),inspectCollectionRecord:vi.fn(),getCollectionMetadataFields:vi.fn(),getCollectionQueryStatus:vi.fn(),queryCollection:vi.fn(),setActiveCollection:vi.fn(),refreshCollection:vi.fn()}}));
vi.mock("@/components/catalog/CollectionInspector",()=>({CollectionInspector:({record}:{record:CollectionRecord})=><div data-testid="collection-inspector">{record.id}</div>}));
vi.mock("@/components/catalog/CatalogGlobeWorkspace",()=>({CatalogGlobeWorkspace:({active}:{active:boolean})=>active?<div data-testid="catalog-globe-workspace"/>:null}));

const record:CollectionRecord={id:"source-123",path:"/data/source-123.tif",src:"/api/media/source-123",filename:"source-123.tif",width:100,height:100,caption:"Deep-linked source",acquired_start:null,acquired_end:null,payload:{source_id:"source-123"}};
const inspection:CollectionInspect={record,source:{width:100,height:100,band_count:1,band_names:["band-1"],dtypes:["uint8"],nodata:null,crs:null,geo_bbox:null,tile_size:256,max_level:0,fingerprint:null,remote_rendered:false,native_values:true,tile_endpoint:"/api/services/v1/media/records/imagery/source-123/tiles",pixel_endpoint:"/api/services/v1/media/records/imagery/source-123/pixel",histogram_endpoint:"/api/services/v1/media/records/imagery/source-123/histogram",download_endpoint:"/api/services/v1/media/records/imagery/source-123/download",assets:[],selected_asset_id:null,preview_asset_id:null,default_inspection_asset_id:null}};

describe("Catalog source deep link",()=>{
  beforeEach(()=>{window.history.replaceState({},"","/catalog?source_id=source-123");vi.mocked(collectionApi.getCollectionBootstrap).mockResolvedValue({active:"imagery",resolved:"imagery",collections:["imagery"],records:[],next_cursor:null,total:0,default_sort:{field:"source_id",direction:"asc"}});vi.mocked(collectionApi.inspectCollectionRecord).mockResolvedValue(inspection)});
  it("loads and opens an explicitly linked source_id",async()=>{render(<CatalogPage/>);await waitFor(()=>expect(collectionApi.inspectCollectionRecord).toHaveBeenCalledWith("source-123"));expect((await screen.findByTestId("collection-inspector")).textContent).toContain("source-123")});
  it("announces a missing target while keeping the browser usable",async()=>{vi.mocked(collectionApi.inspectCollectionRecord).mockRejectedValueOnce(new Error("not found"));render(<CatalogPage/>);expect((await screen.findByRole("alert")).textContent).toContain("Collection source source-123 was not found");expect(screen.getByText("No records match the current search and filters.")).toBeTruthy()});
  it("switches to a shareable globe view",async()=>{window.history.replaceState({},"","/catalog");render(<CatalogPage/>);await screen.findByText("No records match the current search and filters.");fireEvent.click(screen.getByRole("button",{name:/globe/i}));expect(screen.getByTestId("catalog-globe-workspace")).toBeInTheDocument();expect(window.location.search).toBe("?view=globe")});
});
