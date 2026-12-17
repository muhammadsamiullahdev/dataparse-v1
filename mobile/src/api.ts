import { Platform } from "react-native";
import * as FileSystem from "expo-file-system/legacy";
import * as Sharing from "expo-sharing";
import { formatMoney, normalizeCurrency } from "./currency";

export type DocumentStatus = "PENDING" | "PROCESSING" | "VERIFIED" | "REQUIRES_AUDIT" | "REJECTED";
export type BoundingBox = [number, number, number, number, number];

export interface LineItem {
  line_id?: string;
  line_number: number;
  description: string;
  quantity: number;
  unit_price: number;
  total_price: number;
  confidence?: number;
  bounding_box?: BoundingBox | null;
}

export interface DocumentResponse {
  document_id: string;
  file_name: string;
  status: DocumentStatus;
  vendor_name: string | null;
  invoice_number: string | null;
  invoice_date: string | null;
  currency: string;
  subtotal: number | null;
  discount_amount: number | null;
  tax_amount: number | null;
  shipping_amount: number | null;
  tip_amount: number | null;
  grand_total: number | null;
  confidence_score: number | null;
  math_verified: boolean;
  math_discrepancy: number | null;
  processing_time_ms: number | null;
  created_at: string;
  bounding_boxes?: {
    vendor?: BoundingBox | null;
    inv?: BoundingBox | null;
    date?: BoundingBox | null;
    sub?: BoundingBox | null;
    tax?: BoundingBox | null;
    disc?: BoundingBox | null;
    ship?: BoundingBox | null;
    tip?: BoundingBox | null;
    grand?: BoundingBox | null;
    lines?: (BoundingBox | null)[];
    [key: string]: unknown;
  } | null;
  line_items: LineItem[];
}

export interface Metrics {
  total_documents: number;
  verified_count: number;
  requires_audit_count: number;
  rejected_count: number;
  auto_acceptance_rate_pct: number;
  average_confidence: number;
  average_discrepancy: number;
  top_audit_flags: Array<{ code: string; count: number }>;
}

export interface JobStatus {
  job_id: string;
  document_id: string;
  status: string;
  progress?: number;
  progress_pct?: number;
  message?: string;
  current_step?: string | null;
  error?: string | null;
  error_message?: string | null;
}

export interface AuditLog {
  log_id: string;
  field_modified: string;
  old_value: string | null;
  new_value: string | null;
  modified_at: string;
}

const host = process.env.EXPO_PUBLIC_API_BASE_URL ||
  (Platform.OS === "android" ? "http://10.0.2.2:8000" : "http://127.0.0.1:8000");
export const API_BASE = `${host.replace(/\/$/, "")}/api/v1`;

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, init);
  if (!response.ok) {
    const payload = await response.json().catch(() => null);
    const detail = typeof payload?.detail === "string" ? payload.detail : response.statusText;
    throw new Error(detail || `Request failed (${response.status})`);
  }
  return response.json() as Promise<T>;
}

export const getDocuments = (status = "ALL") => {
  const query = status === "ALL" ? "" : `&status=${encodeURIComponent(status)}`;
  return request<{ total: number; documents: DocumentResponse[] }>(`/documents?skip=0&limit=50${query}`);
};
export const getMetrics = () => request<Metrics>("/verification/metrics");
export const getHealth = () => request<{ status: string; model_loaded: boolean }>("/health");
export const getDocument = (id: string) => request<DocumentResponse>(`/documents/${id}`);
export const getJobStatus = (id: string) => request<JobStatus>(`/jobs/${id}`);
export const getAuditHistory = (id: string) => request<AuditLog[]>(`/audit/${id}/history`).catch(() => []);

export async function uploadDocument(asset: { uri: string; name: string; mimeType?: string }) {
  const data = new FormData();
  data.append("file", { uri: asset.uri, name: asset.name, type: asset.mimeType || "application/octet-stream" } as unknown as Blob);
  return request<{ document_id?: string; job_id?: string; status?: string; message?: string }>(
    "/documents/upload?async_mode=true&mock=false&preprocess=true",
    { method: "POST", body: data },
  );
}

export async function submitAudit(id: string, field: string, value: string) {
  return request<DocumentResponse>(`/documents/${id}/audit`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ field_modified: field, new_value: value, operator_id: "operator_mobile" }),
  });
}

export async function updateLineItems(id: string, lines: Array<{ description: string; quantity: number; unit_price: number; total_price: number; confidence: number; bounding_box: BoundingBox | null }>) {
  return request<DocumentResponse>(`/documents/${id}/line-items`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      operator_id: "operator_mobile",
      line_items: lines.map((line, index) => ({ line_number: index + 1, ...line })),
    }),
  });
}

export const reverifyDocument = (id: string) => request<DocumentResponse>(`/documents/${id}/reverify`, { method: "POST" });

export function fmt(cents: number, currencyCode = "USD") { return formatMoney(cents, currencyCode); }
export function cents(value: string | number | null | undefined) {
  if (value == null) return 0;
  const amount = Number.parseFloat(String(value).replace(/[^0-9.\-]/g, ""));
  return Number.isFinite(amount) ? Math.round(amount * 100) : 0;
}
export const currency = (value: number | null | undefined, currencyCode = "USD") => value == null ? "—" : fmt(Math.round(value * 100), currencyCode);

export async function shareExport(documentId: string, kind: "json" | "excel" | "csv", batch = false, status = "ALL") {
  const suffix = batch ? `documents/export/batch/${kind}${status === "ALL" ? "" : `?status=${encodeURIComponent(status)}`}` : `documents/${documentId}/export/${kind}`;
  const filename = batch ? `dataparse_batch.${kind === "excel" ? "xlsx" : kind}` : `${documentId}.${kind === "excel" ? "xlsx" : kind}`;
  const localUri = `${FileSystem.cacheDirectory}${filename}`;
  const result = await FileSystem.downloadAsync(`${API_BASE}/${suffix}`, localUri);
  if (result.status !== 200) throw new Error(`Export failed (${result.status})`);
  if (await Sharing.isAvailableAsync()) await Sharing.shareAsync(result.uri);
  else throw new Error("File sharing is unavailable on this device.");
}

export type EditableLine = { d: string; q: string; u: string; t: string; c: number; bb: BoundingBox | null };
export type EditableField = { label: string; v: string; c: number; bb: BoundingBox | null };
export type EditableDocument = {
  id: string; file: string; status: DocumentStatus; currency: string;
  fields: Record<string, EditableField>;
  lines: EditableLine[];
};

export function mapDocument(doc: DocumentResponse): EditableDocument {
  const confidence = doc.confidence_score ?? 0.95;
  const boxes = doc.bounding_boxes;
  const make = (label: string, value: string, key: string): EditableField => {
    const candidate = boxes?.[key];
    const bb = Array.isArray(candidate) && candidate.length === 5 ? candidate as BoundingBox : null;
    return { label, v: value, c: confidence, bb };
  };
  const money = (value: number | null) => value == null ? "0.00" : value.toFixed(2);
  return {
    id: doc.document_id,
    file: doc.file_name,
    status: doc.status,
    currency: normalizeCurrency(doc.currency),
    fields: {
      vendor: make("Vendor", doc.vendor_name || "", "vendor"),
      inv: make("Invoice number", doc.invoice_number || "", "inv"),
      date: make("Date", doc.invoice_date || doc.created_at?.slice(0, 10) || "", "date"),
      sub: make("Subtotal", money(doc.subtotal), "sub"),
      disc: make("Discount", money(doc.discount_amount), "disc"),
      tax: make("Tax", money(doc.tax_amount), "tax"),
      ship: make("Shipping / service", money(doc.shipping_amount), "ship"),
      tip: make("Tip", money(doc.tip_amount), "tip"),
      grand: make("Grand total", money(doc.grand_total), "grand"),
    },
    lines: (doc.line_items || []).map((line, index) => ({
      d: line.description || "", q: String(line.quantity ?? 1),
      u: (line.unit_price ?? 0).toFixed(2), t: (line.total_price ?? 0).toFixed(2),
      c: line.confidence ?? confidence, bb: line.bounding_box ?? boxes?.lines?.[index] ?? null,
    })),
  };
}
