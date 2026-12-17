export type DocumentStatus =
  | "PENDING"
  | "PROCESSING"
  | "VERIFIED"
  | "REQUIRES_AUDIT"
  | "REJECTED";

export type BoundingBox = [number, number, number, number, number]; // [page_idx, x0, y0, x1, y1] on 1000 grid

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
  address: string | null;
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
  audit_flags: string | null;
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
    [key: string]: any;
  } | null;
  line_items: LineItem[];
}

export interface DocumentListResponse {
  total: number;
  skip: number;
  limit: number;
  documents: DocumentResponse[];
}

export interface VerificationMetricsResponse {
  total_documents: number;
  verified_count: number;
  requires_audit_count: number;
  rejected_count: number;
  auto_acceptance_rate_pct: number;
  average_confidence: number;
  average_discrepancy: number;
  top_audit_flags: Array<{ code: string; count: number }>;
}

export interface AuditLogResponse {
  log_id: string;
  document_id: string;
  field_modified: string;
  old_value: string | null;
  new_value: string | null;
  operator_id: string;
  modified_at: string;
}

export interface JobStatusResponse {
  job_id: string;
  document_id: string;
  status: "PENDING" | "PROCESSING" | "SUCCESS" | "FAILED" | "COMPLETED" | "QUEUED" | "RUNNING";
  progress?: number;
  progress_pct?: number;
  message?: string;
  current_step?: string | null;
  error?: string | null;
  error_message?: string | null;
  created_at?: string;
  completed_at?: string | null;
  processing_time_ms?: number | null;
  result?: any;
}

export interface HealthResponse {
  status: string;
  app: string;
  version: string;
  model_loaded: boolean;
  total_documents: number;
  verified_count: number;
  audit_count: number;
}

export interface FieldItem {
  label: string;
  v: string;
  c: number;
  bb: BoundingBox | null;
}

export interface LineItemAudit {
  d: string;
  q: string;
  u: string;
  t: string;
  c: number;
  bb: BoundingBox | null;
}

export interface AuditDocState {
  id: string;
  file: string;
  status: DocumentStatus;
  currency: string;
  fields: {
    vendor: FieldItem;
    inv: FieldItem;
    date: FieldItem;
    sub: FieldItem;
    disc: FieldItem;
    tax: FieldItem;
    ship: FieldItem;
    tip: FieldItem;
    grand: FieldItem;
    [key: string]: FieldItem;
  };
  lines: LineItemAudit[];
}
