"use client";

import React, { useEffect, useRef, useCallback } from "react";
import { DocumentStatus } from "../../lib/types";
import {
  getDocument,
  cents,
  fmt,
  submitAudit,
  reverifyDocument,
  updateLineItems,
  getExportJsonUrl,
  getExportExcelUrl,
  getExportCsvUrl,
} from "../../lib/api";
import { useAuditStore } from "../../lib/store";
import { DocumentCanvas } from "../canvas/DocumentCanvas";
import { AuditHistorySheet } from "../editor/AuditHistorySheet";
import { Plus, Trash2, Calculator, CheckCircle2, AlertTriangle, ArrowLeft } from "lucide-react";
import { CURRENCIES, currencySymbol } from "../../lib/currency";

interface AuditViewProps {
  documentId: string;
  onBack: () => void;
  onShowToast: (msg: string) => void;
  onStatusUpdated?: (docId: string, status: DocumentStatus) => void;
}

export function AuditView({
  documentId,
  onBack,
  onShowToast,
  onStatusUpdated,
}: AuditViewProps) {
  const {
    doc,
    origDoc,
    loading,
    saving,
    selectedKey,
    hoveredKey,
    showBboxes,
    localEdits,
    initDocument,
    setLoading,
    setSaving,
    setSelectedKey,
    setHoveredKey,
    toggleBboxes,
    updateField,
    updateCurrency,
    updateLineItem,
    addLineItem,
    removeLineItem,
    autoFixSubtotal,
    autoFixGrandTotal,
    setDocumentStatus,
    getMathSummary,
  } = useAuditStore();

  const inputsRef = useRef<Map<string, HTMLInputElement>>(new Map());

  // Fetch document on mount
  useEffect(() => {
    let active = true;
    const load = async () => {
      try {
        setLoading(true);
        const data = await getDocument(documentId);
        if (active) {
          initDocument(data);
        }
      } catch (err: any) {
        if (active) onShowToast(err.message || "Failed to load document");
      }
    };

    load();
    return () => {
      active = false;
    };
  }, [documentId, initDocument, setLoading, onShowToast]);

  // Derived real-time math summary from Zustand store
  const math = getMathSummary();

  // Bidirectional selection & focus
  const handleSelectKey = useCallback(
    (k: string, focusInput = false) => {
      setSelectedKey(k);
      if (focusInput) {
        // Find input element for field or line item
        let el = inputsRef.current.get(k);
        if (!el && k.startsWith("l")) {
          // If line item, default to description or line total input
          el = inputsRef.current.get(`${k}-d`) || inputsRef.current.get(`${k}-t`);
        }
        if (el) {
          el.focus();
          el.scrollIntoView({ behavior: "smooth", block: "center" });
        }
      }
    },
    [setSelectedKey]
  );

  // Save corrections and re-verify
  const handleSaveAndReverify = async () => {
    if (!doc || !origDoc) return;
    setSaving(true);

    try {
      // 1. Submit field modifications to backend audit endpoint
      const fieldKeys = [
        "vendor",
        "inv",
        "date",
        "sub",
        "disc",
        "tax",
        "ship",
        "tip",
        "grand",
      ] as const;

      const backendFieldMap: Record<string, string> = {
        vendor: "vendor_name",
        inv: "invoice_number",
        date: "invoice_date",
        sub: "subtotal",
        disc: "discount_amount",
        tax: "tax_amount",
        ship: "shipping_amount",
        tip: "tip_amount",
        grand: "grand_total",
      };

      for (const k of fieldKeys) {
        const currentVal = doc.fields[k]?.v;
        const originalVal = origDoc.fields[k]?.v;
        if (currentVal !== undefined && currentVal !== originalVal) {
          const bField = backendFieldMap[k] || k;
          await submitAudit(doc.id, bField, String(currentVal));
        }
      }

      if (doc.currency !== origDoc.currency) {
        await submitAudit(doc.id, "currency", doc.currency);
      }

      // 2. Persist line item edits, additions, or deletions
      const linesChanged =
        doc.lines.length !== origDoc.lines.length ||
        doc.lines.some((l, idx) => {
          const orig = origDoc.lines[idx];
          return (
            !orig ||
            l.d !== orig.d ||
            l.q !== orig.q ||
            l.u !== orig.u ||
            l.t !== orig.t
          );
        });
      if (linesChanged) {
        await updateLineItems(doc.id, doc.lines);
      }

      // 3. Reverify on backend against persisted fields and line items
      const verifiedDoc = await reverifyDocument(doc.id);
      initDocument(verifiedDoc);
      const nextStatus: DocumentStatus = verifiedDoc.status;
      onStatusUpdated?.(doc.id, nextStatus);

      onShowToast(
        verifiedDoc.math_verified && nextStatus === "VERIFIED"
          ? "Saved successfully. All 3 mathematical checks verified!"
          : "Saved. Discrepancies still require auditor review."
      );
    } catch (err: any) {
      onShowToast(err.message || "Failed to save document corrections");
    } finally {
      setSaving(false);
    }
  };

  if (loading || !doc || !origDoc) {
    return (
      <section className="view">
        <button type="button" className="btn back" onClick={onBack}>
          <ArrowLeft size={16} style={{ display: "inline", marginRight: "6px" }} />
          Back to documents
        </button>
        <p className="muted" style={{ padding: "60px", textAlign: "center" }}>
          Loading document audit canvas...
        </p>
      </section>
    );
  }

  const vendorName = doc.fields.vendor?.v || "Document";

  return (
    <section className="view">
      <button type="button" className="btn back" onClick={onBack}>
        <ArrowLeft size={16} style={{ display: "inline", marginRight: "6px" }} />
        Back to documents
      </button>

      <header className="top">
        <div>
          <h1>{doc.file}</h1>
          <p className="muted">
            {vendorName} · Two-Stage OCR + LLM · Spatial Alignment
          </p>
        </div>
        <span className={`pill ${doc.status}`}>
          {doc.status
            .replace("_", " ")
            .toLowerCase()
            .replace(/^./, (x) => x.toUpperCase())}
        </span>
      </header>

      {/* Split-Screen Audit Layout */}
      <div className="audit">
        {/* Left Side: Interactive Document Canvas Viewer */}
        <DocumentCanvas
          doc={doc}
          origDoc={origDoc}
          selectedKey={selectedKey}
          hoveredKey={hoveredKey}
          badKeys={math.badKeys}
          showBboxes={showBboxes}
          onSelectKey={handleSelectKey}
          onHoverKey={setHoveredKey}
          onToggleBboxes={toggleBboxes}
        />

        {/* Right Side: Editable Form Panel & Live Verification */}
        <div className="raise panel">
          {/* Vendor and Invoice Header Fields */}
          <div className="sec">
            <h2>Vendor and invoice</h2>
            <div className="grid2">
              <label className="f" style={{ gridColumn: "1/-1" }}>
                <span className="lc">
                  <span>Vendor</span>
                  <span className={doc.fields.vendor.c < 0.85 ? "low" : ""}>
                    {doc.fields.vendor.c < 0.85 ? "Low confidence " : ""}
                    {doc.fields.vendor.c.toFixed(2)}
                  </span>
                </span>
                <input
                  ref={(el) => {
                    if (el) inputsRef.current.set("vendor", el);
                  }}
                  className={`in num ${selectedKey === "vendor" ? "sel" : ""}`}
                  value={doc.fields.vendor.v}
                  onFocus={() => handleSelectKey("vendor")}
                  onChange={(e) => updateField("vendor", e.target.value)}
                />
              </label>

              <label className="f">
                <span className="lc">
                  <span>Invoice number</span>
                  <span className={doc.fields.inv.c < 0.85 ? "low" : ""}>
                    {doc.fields.inv.c < 0.85 ? "Low confidence " : ""}
                    {doc.fields.inv.c.toFixed(2)}
                  </span>
                </span>
                <input
                  ref={(el) => {
                    if (el) inputsRef.current.set("inv", el);
                  }}
                  className={`in num ${selectedKey === "inv" ? "sel" : ""}`}
                  value={doc.fields.inv.v}
                  onFocus={() => handleSelectKey("inv")}
                  onChange={(e) => updateField("inv", e.target.value)}
                />
              </label>

              <label className="f">
                <span className="lc">
                  <span>Date</span>
                  <span className={doc.fields.date.c < 0.85 ? "low" : ""}>
                    {doc.fields.date.c < 0.85 ? "Low confidence " : ""}
                    {doc.fields.date.c.toFixed(2)}
                  </span>
                </span>
                <input
                  ref={(el) => {
                    if (el) inputsRef.current.set("date", el);
                  }}
                  className={`in num ${selectedKey === "date" ? "sel" : ""}`}
                  value={doc.fields.date.v}
                  onFocus={() => handleSelectKey("date")}
                  onChange={(e) => updateField("date", e.target.value)}
                />
              </label>
            </div>
          </div>

          {/* Line Items Section with Add/Delete & Auto-Recalculate */}
          <div className="sec">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <h2>Line items ({doc.lines.length})</h2>
              <button
                type="button"
                className="btn"
                style={{ fontSize: "12px", padding: "4px 10px" }}
                onClick={addLineItem}
                title="Add a new line item row"
              >
                <Plus size={14} style={{ display: "inline", marginRight: "4px" }} />
                Add Item
              </button>
            </div>

            <div className="li head" style={{ gridTemplateColumns: "2.2fr 0.6fr 0.9fr 0.9fr 30px" }}>
              <span>Description</span>
              <span>Qty</span>
              <span>Unit price ({currencySymbol(doc.currency)})</span>
              <span>Line total ({currencySymbol(doc.currency)})</span>
              <span></span>
            </div>

            <div style={{ display: "grid", gap: "10px" }}>
              {doc.lines.map((l, i) => {
                const isSelected = selectedKey === "l" + i;
                const isLineBad = math.rowBad.includes(i);

                return (
                  <div
                    key={`line-${i}`}
                    className="li"
                    style={{ gridTemplateColumns: "2.2fr 0.6fr 0.9fr 0.9fr 30px" }}
                  >
                    <input
                      ref={(el) => {
                        if (el) inputsRef.current.set(`l${i}-d`, el);
                      }}
                      className={`in num ${isSelected ? "sel" : ""}`}
                      value={l.d}
                      aria-label={`Line ${i + 1} description`}
                      placeholder="Item description"
                      onFocus={() => handleSelectKey(`l${i}`)}
                      onChange={(e) => updateLineItem(i, "d", e.target.value)}
                    />
                    <input
                      ref={(el) => {
                        if (el) inputsRef.current.set(`l${i}-q`, el);
                      }}
                      className={`in num ${isSelected ? "sel" : ""}`}
                      value={l.q}
                      aria-label={`Line ${i + 1} quantity`}
                      placeholder="1"
                      onFocus={() => handleSelectKey(`l${i}`)}
                      onChange={(e) => updateLineItem(i, "q", e.target.value)}
                    />
                    <input
                      ref={(el) => {
                        if (el) inputsRef.current.set(`l${i}-u`, el);
                      }}
                      className={`in num ${isSelected ? "sel" : ""}`}
                      value={l.u}
                      aria-label={`Line ${i + 1} unit price`}
                      placeholder="0.00"
                      onFocus={() => handleSelectKey(`l${i}`)}
                      onChange={(e) => updateLineItem(i, "u", e.target.value)}
                    />
                    <input
                      ref={(el) => {
                        if (el) inputsRef.current.set(`l${i}-t`, el);
                      }}
                      className={`in num ${isSelected ? "sel" : ""} ${
                        isLineBad ? "bad" : ""
                      }`}
                      value={l.t}
                      aria-label={`Line ${i + 1} total`}
                      placeholder="0.00"
                      onFocus={() => handleSelectKey(`l${i}`)}
                      onChange={(e) => updateLineItem(i, "t", e.target.value, false)}
                    />
                    <button
                      type="button"
                      className="btn"
                      style={{
                        padding: "6px",
                        color: "var(--err)",
                        display: "grid",
                        placeItems: "center",
                      }}
                      onClick={() => removeLineItem(i)}
                      title={`Remove line ${i + 1}`}
                      aria-label={`Remove line ${i + 1}`}
                    >
                      <Trash2 size={14} />
                    </button>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Totals Section */}
          <div className="sec">
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "12px" }}>
              <h2>Totals</h2>
              <label className="f" style={{ display: "flex", alignItems: "center", gap: "8px", width: "auto" }}>
                <span>Currency</span>
                <select className="in" aria-label="Currency" value={doc.currency} onChange={(e) => updateCurrency(e.target.value)}>
                  {CURRENCIES.map((code) => <option key={code} value={code}>{code}</option>)}
                </select>
              </label>
            </div>
            <div className="grid2">
              {(
                [
                  ["sub", "Subtotal"],
                  ["disc", "Discount"],
                  ["tax", "Tax"],
                  ["ship", "Shipping / service"],
                  ["tip", "Tip"],
                  ["grand", "Grand total"],
                ] as const
              ).map(([k, label]) => {
                const item = doc.fields[k];
                const isBad =
                  (k === "sub" && (!math.k1 || !math.k3)) ||
                  (k === "grand" && !math.k2);

                return (
                  <label key={k} className="f">
                    <span className="lc">
                      <span>{label} ({currencySymbol(doc.currency)})</span>
                      <span className={item.c < 0.85 ? "low" : ""}>
                        {item.c < 0.85 ? "Low confidence " : ""}
                        {item.c.toFixed(2)}
                      </span>
                    </span>
                    <input
                      ref={(el) => {
                        if (el) inputsRef.current.set(k, el);
                      }}
                      className={`in num ${selectedKey === k ? "sel" : ""} ${
                        isBad ? "bad" : ""
                      }`}
                      value={item.v}
                      onFocus={() => handleSelectKey(k)}
                      onChange={(e) => updateField(k, e.target.value)}
                    />
                  </label>
                );
              })}
            </div>
          </div>

          {/* 3-Way Deterministic Financial Checks */}
          <div className="inset checks">
            <div className={`chk ${math.k1 ? "ok" : "no"}`}>
              <em>{math.k1 ? "✓" : "✕"}</em>
              <div style={{ flex: 1 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <b>Line items add up to subtotal</b>
                  {!math.k1 && math.ext > 0 && (
                    <button
                      type="button"
                      className="btn"
                      style={{ fontSize: "11px", padding: "2px 8px" }}
                      onClick={autoFixSubtotal}
                      title="Set subtotal to line items sum"
                    >
                      <Calculator size={12} style={{ display: "inline", marginRight: "4px" }} />
                      Sync subtotal ({fmt(math.ext, doc.currency)})
                    </button>
                  )}
                </div>
                <span className="muted">
                  Qty × unit price = {fmt(math.ext, doc.currency)}, subtotal says{" "}
                  {fmt(cents(doc.fields.sub?.v), doc.currency)}
                </span>
              </div>
            </div>

            <div className={`chk ${math.k3 ? "ok" : "no"}`}>
              <em>{math.k3 ? "✓" : "✕"}</em>
              <div style={{ flex: 1 }}>
                <b>Line totals match their rows</b>
                <br />
                <span className="muted">
                  Sum of line totals = {fmt(math.lt, doc.currency)}
                  {math.rowBad.length > 0 &&
                    ` (Mismatch in Line ${math.rowBad.map((i) => i + 1).join(", ")})`}
                </span>
              </div>
            </div>

            <div className={`chk ${math.k2 ? "ok" : "no"}`}>
              <em>{math.k2 ? "✓" : "✕"}</em>
              <div style={{ flex: 1 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <b>Subtotal − discount + tax + fees + tip = grand total</b>
                  {!math.k2 && math.exp > 0 && (
                    <button
                      type="button"
                      className="btn"
                      style={{ fontSize: "11px", padding: "2px 8px" }}
                      onClick={autoFixGrandTotal}
                      title="Set grand total to formula result"
                    >
                      <Calculator size={12} style={{ display: "inline", marginRight: "4px" }} />
                      Fix total ({fmt(math.exp, doc.currency)})
                    </button>
                  )}
                </div>
                <span className="muted">
                  Expected {fmt(math.exp, doc.currency)}, grand total says{" "}
                  {fmt(cents(doc.fields.grand?.v), doc.currency)}
                </span>
              </div>
            </div>
          </div>

          {/* Verdict Banner */}
          <div className="verdict">
            <div>
              <span className="muted" style={{ fontSize: "13px" }}>
                Discrepancy
              </span>
              <br />
              <b
                className="num"
                style={{ color: math.disc === 0 ? "var(--ok)" : "var(--err)" }}
              >
                {fmt(math.disc, doc.currency)}
              </b>
            </div>
            <div style={{ textAlign: "right" }}>
              <span className="muted" style={{ fontSize: "13px" }}>
                Confidence (needs ≥ 0.85)
              </span>
              <br />
              <b
                className="num"
                style={{
                  color: math.conf >= 0.85 ? "var(--ok)" : "var(--warn)",
                }}
              >
                {math.conf.toFixed(2)}
              </b>
            </div>
          </div>

          {/* Action Buttons */}
          <div className="actions">
            <button
              type="button"
              className="btn primary"
              disabled={saving}
              onClick={handleSaveAndReverify}
            >
              {saving ? "Saving..." : "Save and re-verify"}
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => {
                window.location.href = getExportJsonUrl(doc.id);
                onShowToast("Downloading JSON");
              }}
            >
              Export JSON
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => {
                window.location.href = getExportExcelUrl(doc.id);
                onShowToast("Downloading Excel");
              }}
            >
              Export Excel
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => {
                window.location.href = getExportCsvUrl(doc.id);
                onShowToast("Downloading CSV");
              }}
            >
              Export CSV
            </button>
          </div>

          {/* Audit History Timeline Sheet */}
          <AuditHistorySheet documentId={doc.id} localEdits={localEdits} />
        </div>
      </div>
    </section>
  );
}
