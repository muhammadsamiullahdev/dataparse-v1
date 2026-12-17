import {
  DocumentListResponse,
  DocumentResponse,
  HealthResponse,
  JobStatusResponse,
  VerificationMetricsResponse,
  AuditLogResponse,
  AuditDocState,
  LineItemAudit,
} from "./types";
import { formatMoney, normalizeCurrency } from "./currency";

const API_BASE = "/api/v1";

export const fmt = (cents: number, currency = "USD"): string => formatMoney(cents, currency);

export const cents = (val: string | number | null | undefined): number => {
  if (val === null || val === undefined) return 0;
  const n = parseFloat(String(val).replace(/[^0-9.\-]/g, ""));
  return isNaN(n) ? 0 : Math.round(n * 100);
};

export async function getHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/health`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Health check failed: ${res.statusText}`);
  return res.json();
}

export async function getMetrics(): Promise<VerificationMetricsResponse> {
  const res = await fetch(`${API_BASE}/verification/metrics`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Failed to fetch metrics: ${res.statusText}`);
  return res.json();
}

export async function getDocuments(
  statusFilter?: string,
  skip = 0,
  limit = 50
): Promise<DocumentListResponse> {
  let url = `${API_BASE}/documents?skip=${skip}&limit=${limit}`;
  if (statusFilter && statusFilter !== "ALL") {
    url += `&status=${encodeURIComponent(statusFilter)}`;
  }
  const res = await fetch(url, { cache: "no-store" });
  if (!res.ok) throw new Error(`Failed to list documents: ${res.statusText}`);
  return res.json();
}

export async function getDocument(id: string): Promise<DocumentResponse> {
  const res = await fetch(`${API_BASE}/documents/${id}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Failed to fetch document ${id}: ${res.statusText}`);
  return res.json();
}

export function getDocumentFileUrl(id: string): string {
  return `${API_BASE}/documents/${id}/file`;
}

export async function uploadDocument(
  file: File,
  asyncMode = true
): Promise<{ document_id?: string; job_id?: string; status?: string; message?: string }> {
  const fd = new FormData();
  fd.append("file", file);
  const url = `${API_BASE}/documents/upload?async_mode=${asyncMode}&mock=false&preprocess=true`;
  const res = await fetch(url, {
    method: "POST",
    body: fd,
  });
  if (!res.ok) {
    const errorData = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(errorData.detail || "Upload failed");
  }
  return res.json();
}

export async function getJobStatus(jobId: string): Promise<JobStatusResponse> {
  const res = await fetch(`${API_BASE}/jobs/${jobId}`, { cache: "no-store" });
  if (!res.ok) throw new Error(`Failed to poll job ${jobId}`);
  return res.json();
}

export async function submitAudit(
  documentId: string,
  fieldModified: string,
  newValue: string,
  status?: string,
  operatorId = "operator_web"
): Promise<DocumentResponse> {
  const res = await fetch(`${API_BASE}/documents/${documentId}/audit`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      field_modified: fieldModified,
      new_value: newValue,
      status: status || undefined,
      operator_id: operatorId,
    }),
  });
  if (!res.ok) throw new Error(`Audit update failed: ${res.statusText}`);
  return res.json();
}

export async function reverifyDocument(documentId: string): Promise<DocumentResponse> {
  const res = await fetch(`${API_BASE}/documents/${documentId}/reverify`, {
    method: "POST",
  });
  if (!res.ok) throw new Error(`Reverification failed: ${res.statusText}`);
  return res.json();
}

export async function updateLineItems(
  documentId: string,
  lines: LineItemAudit[],
  operatorId = "operator_web"
): Promise<DocumentResponse> {
  const payload = {
    operator_id: operatorId,
    line_items: lines.map((l, idx) => {
      const qty = parseFloat(l.q);
      const unit = parseFloat(l.u);
      const total = parseFloat(l.t);
      return {
        line_number: idx + 1,
        description: l.d || `Item ${idx + 1}`,
        quantity: Number.isFinite(qty) ? qty : 1,
        unit_price: Number.isFinite(unit) ? unit : 0,
        total_price: Number.isFinite(total) ? total : 0,
        confidence: l.c ?? 1.0,
        bounding_box: l.bb ?? null,
      };
    }),
  };
  const res = await fetch(`${API_BASE}/documents/${documentId}/line-items`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Failed to update line items: ${res.statusText}`);
  return res.json();
}

export async function getAuditHistory(documentId: string): Promise<AuditLogResponse[]> {
  const res = await fetch(`${API_BASE}/audit/${documentId}/history`, { cache: "no-store" });
  if (!res.ok) return [];
  return res.json();
}

export function getExportJsonUrl(documentId: string): string {
  return `${API_BASE}/documents/${documentId}/export/json`;
}

export function getExportExcelUrl(documentId: string): string {
  return `${API_BASE}/documents/${documentId}/export/excel`;
}

export function getExportCsvUrl(documentId: string): string {
  return `${API_BASE}/documents/${documentId}/export/csv`;
}

export function getBatchExportExcelUrl(status?: string): string {
  const query = status ? `?status=${encodeURIComponent(status)}` : "";
  return `${API_BASE}/documents/export/batch/excel${query}`;
}

export function getBatchExportCsvUrl(status?: string): string {
  const query = status ? `?status=${encodeURIComponent(status)}` : "";
  return `${API_BASE}/documents/export/batch/csv${query}`;
}

export function getBatchExportJsonUrl(status?: string): string {
  const query = status ? `?status=${encodeURIComponent(status)}` : "";
  return `${API_BASE}/documents/export/batch/json${query}`;
}

/**
 * Transforms a backend DocumentResponse into the editable AuditDocState structure
 * with real coordinates or fallback scan layout.
 */
export function mapDocumentToAuditState(doc: DocumentResponse): AuditDocState {
  const conf = doc.confidence_score ?? 0.95;
  const subVal = doc.subtotal != null ? doc.subtotal.toFixed(2) : "0.00";
  const discVal = doc.discount_amount != null ? doc.discount_amount.toFixed(2) : "0.00";
  const taxVal = doc.tax_amount != null ? doc.tax_amount.toFixed(2) : "0.00";
  const shipVal = doc.shipping_amount != null ? doc.shipping_amount.toFixed(2) : "0.00";
  const tipVal = doc.tip_amount != null ? doc.tip_amount.toFixed(2) : "0.00";
  const grandVal = doc.grand_total != null ? doc.grand_total.toFixed(2) : "0.00";

  const bboxes = doc.bounding_boxes;

  return {
    id: doc.document_id,
    file: doc.file_name,
    status: doc.status,
    currency: normalizeCurrency(doc.currency),
    fields: {
      vendor: {
        label: "Vendor",
        v: doc.vendor_name || "",
        c: conf,
        bb: bboxes?.vendor || null,
      },
      inv: {
        label: "Invoice number",
        v: doc.invoice_number || "",
        c: conf,
        bb: bboxes?.inv || null,
      },
      date: {
        label: "Date",
        v: doc.invoice_date || (doc.created_at ? doc.created_at.slice(0, 10) : ""),
        c: conf,
        bb: bboxes?.date || null,
      },
      sub: {
        label: "Subtotal",
        v: subVal,
        c: conf,
        bb: bboxes?.sub || null,
      },
      disc: {
        label: "Discount",
        v: discVal,
        c: conf,
        bb: bboxes?.disc || null,
      },
      tax: {
        label: "Tax",
        v: taxVal,
        c: conf,
        bb: bboxes?.tax || null,
      },
      ship: {
        label: "Shipping / service",
        v: shipVal,
        c: conf,
        bb: bboxes?.ship || null,
      },
      tip: {
        label: "Tip",
        v: tipVal,
        c: conf,
        bb: bboxes?.tip || null,
      },
      grand: {
        label: "Grand total",
        v: grandVal,
        c: conf,
        bb: bboxes?.grand || null,
      },
    },
    lines: (doc.line_items || []).map((l, i) => {
      return {
        d: l.description || "",
        q: String(l.quantity ?? 1),
        u: (l.unit_price != null ? l.unit_price : 0).toFixed(2),
        t: (l.total_price != null ? l.total_price : 0).toFixed(2),
        c: l.confidence ?? conf,
        bb: l.bounding_box || bboxes?.lines?.[i] || null,
      };
    }),
  };
}
