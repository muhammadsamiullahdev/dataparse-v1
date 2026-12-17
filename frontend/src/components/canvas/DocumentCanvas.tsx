"use client";

import React, { useEffect, useRef, useState, useCallback } from "react";
import { AuditDocState, BoundingBox } from "../../lib/types";
import { currencySymbol } from "../../lib/currency";
import { getDocumentFileUrl } from "../../lib/api";
import {
  ZoomIn,
  ZoomOut,
  RotateCcw,
  Eye,
  EyeOff,
  Move,
} from "lucide-react";

interface DocumentCanvasProps {
  doc: AuditDocState;
  origDoc: AuditDocState;
  selectedKey: string | null;
  hoveredKey?: string | null;
  badKeys: Set<string>;
  showBboxes?: boolean;
  onSelectKey: (key: string, focusInput?: boolean) => void;
  onHoverKey?: (key: string | null) => void;
  onToggleBboxes?: () => void;
}

export function DocumentCanvas({
  doc,
  origDoc,
  selectedKey,
  hoveredKey: externalHoveredKey,
  badKeys,
  showBboxes = true,
  onSelectKey,
  onHoverKey,
  onToggleBboxes,
}: DocumentCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [imageLoaded, setImageLoaded] = useState<boolean>(false);
  const imgRef = useRef<HTMLImageElement | null>(null);

  // Zoom & Pan state
  const [zoom, setZoom] = useState<number>(1.0);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState<boolean>(false);
  const [startPan, setStartPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [localHoverKey, setLocalHoverKey] = useState<string | null>(null);
  const [hoverTooltip, setHoverTooltip] = useState<{
    text: string;
    subtext: string;
    x: number;
    y: number;
  } | null>(null);

  const activeHoverKey = externalHoveredKey ?? localHoverKey;

  const getCss = (varName: string): string => {
    if (typeof window === "undefined") return "";
    return getComputedStyle(document.documentElement).getPropertyValue(varName).trim();
  };

  const getBoxOf = useCallback(
    (k: string): BoundingBox | null | undefined => {
      if (k.startsWith("l") && !isNaN(Number(k.slice(1)))) {
        const idx = Number(k.slice(1));
        return doc.lines[idx]?.bb;
      }
      return doc.fields[k]?.bb;
    },
    [doc]
  );

  const getLabelOf = useCallback(
    (k: string): { label: string; value: string } => {
      if (k.startsWith("l") && !isNaN(Number(k.slice(1)))) {
        const idx = Number(k.slice(1));
        const line = doc.lines[idx];
        return {
          label: `Line Item #${idx + 1}`,
          value: line ? `${line.q} × ${line.d || "Item"} = ${currencySymbol(doc.currency)}${line.t}` : "",
        };
      }
      const f = doc.fields[k];
      return {
        label: f?.label || k,
        value: f?.v ? `${f.v}` : "(empty)",
      };
    },
    [doc]
  );

  const getAllKeys = useCallback((): string[] => {
    const fieldKeys = Object.keys(doc.fields).filter((k) => !!doc.fields[k]?.bb);
    const lineKeys = doc.lines
      .map((l, i) => (l.bb ? "l" + i : null))
      .filter((k): k is string => k !== null);
    return [...fieldKeys, ...lineKeys];
  }, [doc]);

  // Load document scan image
  useEffect(() => {
    setImageLoaded(false);
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.src = getDocumentFileUrl(doc.id);
    img.onload = () => {
      imgRef.current = img;
      setImageLoaded(true);
    };
    img.onerror = () => {
      imgRef.current = null;
      setImageLoaded(false);
    };
  }, [doc.id]);

  // Convert normalized 1000-grid coordinates to canvas pixels
  const px = useCallback(
    (b: BoundingBox, W: number, H: number) => ({
      x: b[1] * W,
      y: b[2] * H,
      w: (b[3] - b[1]) * W,
      h: (b[4] - b[2]) * H,
    }),
    []
  );

  // Render canvas contents
  const draw = useCallback(() => {
    const cv = canvasRef.current;
    if (!cv) return;
    const ctx = cv.getContext("2d");
    if (!ctx) return;

    ctx.save();
    ctx.clearRect(0, 0, cv.width, cv.height);

    // Apply Zoom & Pan transforms
    ctx.translate(pan.x, pan.y);
    ctx.scale(zoom, zoom);

    const W = cv.width / 1000;
    const H = cv.height / 1000;

    if (imageLoaded && imgRef.current) {
      ctx.drawImage(imgRef.current, 0, 0, cv.width, cv.height);
    } else {
      // Fallback simulated document surface
      ctx.fillStyle = getCss("--paper") || "#f7f5ef";
      ctx.fillRect(0, 0, cv.width, cv.height);

      ctx.fillStyle = getCss("--paper-ink") || "#2b2b2b";
      ctx.textBaseline = "middle";

      const put = (
        txt: string,
        b: BoundingBox | null | undefined,
        al: CanvasTextAlign,
        sz = 20,
        wt = 400
      ) => {
        if (!b) return;
        const r = px(b, W, H);
        ctx.font = `${wt} ${sz}px Figtree, sans-serif`;
        ctx.textAlign = al;
        const tx =
          al === "left"
            ? r.x + 8
            : al === "right"
            ? r.x + r.w - 8
            : r.x + r.w / 2;
        ctx.fillText(txt, tx, r.y + r.h / 2);
      };

      const o = origDoc;
      if (o.fields.vendor.bb) {
        put(o.fields.vendor.v, o.fields.vendor.bb, "center", 28, 600);
      }
      if (o.fields.inv.bb) {
        put("#" + o.fields.inv.v, o.fields.inv.bb, "left");
      }
      if (o.fields.date.bb) {
        put(o.fields.date.v, o.fields.date.bb, "right");
      }

      o.lines.forEach((l) => {
        if (l.bb) {
          const r = px(l.bb, W, H);
          ctx.font = "20px Figtree, sans-serif";
          ctx.textAlign = "left";
          ctx.fillText(`${l.q} x ${l.d}`, r.x + 8, r.y + r.h / 2);
          ctx.textAlign = "right";
          ctx.fillText(l.t, r.x + r.w - 8, r.y + r.h / 2);
        }
      });

      const totals: Array<[string, string]> = [
        ["sub", "Subtotal"],
        ["tax", "Tax"],
        ["grand", "TOTAL"],
      ];
      totals.forEach(([k, n]) => {
        const b = o.fields[k]?.bb;
        if (b) {
          const r = px(b, W, H);
          ctx.font = `${k === "grand" ? 600 : 400} 21px Figtree, sans-serif`;
          ctx.textAlign = "left";
          ctx.fillText(n, r.x + 8, r.y + r.h / 2);
          ctx.textAlign = "right";
          ctx.fillText(o.fields[k].v, r.x + r.w - 8, r.y + r.h / 2);
        }
      });
    }

    // Render Bounding Boxes if enabled
    if (showBboxes) {
      const all = getAllKeys();
      const accentColor = getCss("--accent") || "#3f5fe0";
      const errColor = getCss("--err") || "#c23a3a";

      all.forEach((k) => {
        const b = getBoxOf(k);
        if (!b) return;
        const r = px(b, W, H);
        const isSel = k === selectedKey;
        const isHov = k === activeHoverKey;
        const isBad = badKeys.has(k);

        ctx.lineWidth = isSel ? 3.5 / zoom : isHov ? 2.5 / zoom : 1.8 / zoom;
        ctx.setLineDash(isBad && !isSel ? [6 / zoom, 4 / zoom] : []);
        ctx.strokeStyle = isSel
          ? accentColor
          : isHov
          ? accentColor
          : isBad
          ? errColor
          : "rgba(90,100,120,.45)";

        if (isSel) {
          ctx.fillStyle = accentColor + "2d";
          ctx.fillRect(r.x, r.y, r.w, r.h);
        } else if (isHov) {
          ctx.fillStyle = accentColor + "15";
          ctx.fillRect(r.x, r.y, r.w, r.h);
        }

        ctx.strokeRect(r.x, r.y, r.w, r.h);
      });

      ctx.setLineDash([]);
    }

    ctx.restore();
  }, [
    doc,
    origDoc,
    selectedKey,
    activeHoverKey,
    badKeys,
    showBboxes,
    imageLoaded,
    zoom,
    pan,
    getAllKeys,
    getBoxOf,
    px,
  ]);

  useEffect(() => {
    draw();
  }, [draw]);

  // Coordinate transformation from screen client to document 1000-grid
  const getDocCoords = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const cv = canvasRef.current;
    if (!cv) return { x: 0, y: 0, clientX: 0, clientY: 0 };
    const rect = cv.getBoundingClientRect();
    const scaleX = rect.width > 0 ? cv.width / rect.width : 1;
    const scaleY = rect.height > 0 ? cv.height / rect.height : 1;
    const canvasX = (e.clientX - rect.left) * scaleX;
    const canvasY = (e.clientY - rect.top) * scaleY;

    // Invert pan and zoom in canvas backing-store coordinates
    const unscaledX = (canvasX - pan.x) / zoom;
    const unscaledY = (canvasY - pan.y) / zoom;

    const normX = (unscaledX / cv.width) * 1000;
    const normY = (unscaledY / cv.height) * 1000;

    const wellRect = containerRef.current?.getBoundingClientRect();
    const clientX = wellRect ? e.clientX - wellRect.left : e.clientX - rect.left;
    const clientY = wellRect ? e.clientY - wellRect.top : e.clientY - rect.top;

    return { x: normX, y: normY, clientX, clientY };
  };

  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    // If was dragging, do not select
    if (isPanning) return;

    const { x, y } = getDocCoords(e);
    const all = getAllKeys().reverse();
    const hit = all.find((k) => {
      const b = getBoxOf(k);
      if (!b) return false;
      return x >= b[1] && x <= b[3] && y >= b[2] && y <= b[4];
    });

    if (hit) {
      onSelectKey(hit, true);
    }
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (isPanning) {
      setPan({
        x: e.clientX - startPan.x,
        y: e.clientY - startPan.y,
      });
      return;
    }

    const { x, y, clientX, clientY } = getDocCoords(e);
    const all = getAllKeys().reverse();
    const hit = all.find((k) => {
      const b = getBoxOf(k);
      if (!b) return false;
      return x >= b[1] && x <= b[3] && y >= b[2] && y <= b[4];
    });

    if (hit) {
      setLocalHoverKey(hit);
      onHoverKey?.(hit);
      const info = getLabelOf(hit);
      setHoverTooltip({
        text: info.label,
        subtext: info.value,
        x: clientX,
        y: clientY - 12,
      });
    } else {
      if (localHoverKey !== null) {
        setLocalHoverKey(null);
        onHoverKey?.(null);
        setHoverTooltip(null);
      }
    }
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    // Middle click or drag with Alt key
    if (e.button === 1 || e.altKey) {
      setIsPanning(true);
      setStartPan({ x: e.clientX - pan.x, y: e.clientY - pan.y });
    }
  };

  const handleMouseUp = () => {
    setIsPanning(false);
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const zoomFactor = e.deltaY < 0 ? 1.1 : 0.9;
    setZoom((prev) => Math.min(3.0, Math.max(0.5, Math.round(prev * zoomFactor * 100) / 100)));
  };

  const handleZoomIn = () => {
    setZoom((prev) => Math.min(3.0, Math.round((prev + 0.2) * 100) / 100));
  };

  const handleZoomOut = () => {
    setZoom((prev) => Math.max(0.5, Math.round((prev - 0.2) * 100) / 100));
  };

  const handleReset = () => {
    setZoom(1.0);
    setPan({ x: 0, y: 0 });
  };

  return (
    <div className="raise viewer" style={{ userSelect: "none" }}>
      {/* Header & Zoom Toolbar */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          marginBottom: "10px",
          gap: "8px",
        }}
      >
        <div>
          <h3>Original Document</h3>
          <p className="muted" style={{ fontSize: "12px", marginTop: "2px" }}>
            Click any field box to edit. Scroll or drag to pan.
          </p>
        </div>

        {/* Floating Zoom & Layer Controls */}
        <div
          style={{
            display: "inline-flex",
            alignItems: "center",
            gap: "4px",
            background: "var(--bg)",
            boxShadow: "var(--inset)",
            padding: "4px 8px",
            borderRadius: "var(--r-s)",
          }}
        >
          <button
            type="button"
            className="btn"
            style={{ padding: "4px 6px", fontSize: "12px", borderRadius: "6px" }}
            onClick={handleZoomOut}
            title="Zoom Out"
            aria-label="Zoom out"
          >
            <ZoomOut size={14} />
          </button>
          <span
            className="num"
            style={{
              fontSize: "12px",
              fontWeight: 600,
              padding: "0 6px",
              minWidth: "42px",
              textAlign: "center",
            }}
          >
            {Math.round(zoom * 100)}%
          </span>
          <button
            type="button"
            className="btn"
            style={{ padding: "4px 6px", fontSize: "12px", borderRadius: "6px" }}
            onClick={handleZoomIn}
            title="Zoom In"
            aria-label="Zoom in"
          >
            <ZoomIn size={14} />
          </button>
          <button
            type="button"
            className="btn"
            style={{ padding: "4px 6px", fontSize: "12px", borderRadius: "6px" }}
            onClick={handleReset}
            title="Reset View"
            aria-label="Reset zoom and pan"
          >
            <RotateCcw size={14} />
          </button>
          <button
            type="button"
            className={`btn ${!showBboxes ? "muted" : ""}`}
            style={{ padding: "4px 6px", fontSize: "12px", borderRadius: "6px" }}
            onClick={onToggleBboxes}
            title={showBboxes ? "Hide Bounding Boxes" : "Show Bounding Boxes"}
            aria-label="Toggle bounding boxes"
          >
            {showBboxes ? <Eye size={14} /> : <EyeOff size={14} />}
          </button>
        </div>
      </div>

      {/* Canvas Well Container */}
      <div
        ref={containerRef}
        className="inset well"
        style={{
          position: "relative",
          overflow: "hidden",
          cursor: isPanning ? "grabbing" : "crosshair",
          minHeight: "560px",
        }}
      >
        <canvas
          ref={canvasRef}
          width={600}
          height={800}
          onClick={handleCanvasClick}
          onMouseMove={handleMouseMove}
          onMouseDown={handleMouseDown}
          onMouseUp={handleMouseUp}
          onMouseLeave={() => {
            setIsPanning(false);
            setLocalHoverKey(null);
            setHoverTooltip(null);
          }}
          onWheel={handleWheel}
          aria-label="Interactive document scan with bounding boxes"
        />

        {/* Interactive Tooltip on Hover */}
        {hoverTooltip && (
          <div
            style={{
              position: "absolute",
              left: `${hoverTooltip.x + 12}px`,
              top: `${hoverTooltip.y}px`,
              background: "var(--ink)",
              color: "var(--bg)",
              padding: "5px 10px",
              borderRadius: "8px",
              fontSize: "12px",
              pointerEvents: "none",
              boxShadow: "0 4px 12px rgba(0,0,0,0.25)",
              zIndex: 10,
              maxWidth: "240px",
              lineHeight: 1.3,
            }}
          >
            <div style={{ fontWeight: 600 }}>{hoverTooltip.text}</div>
            <div style={{ opacity: 0.85, fontSize: "11px" }}>{hoverTooltip.subtext}</div>
          </div>
        )}
      </div>
    </div>
  );
}
