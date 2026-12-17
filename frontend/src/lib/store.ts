import { create } from "zustand";
import { AuditDocState, BoundingBox, DocumentResponse, DocumentStatus } from "./types";
import { mapDocumentToAuditState, cents } from "./api";

export interface LocalEditRecord {
  field: string;
  oldVal: string;
  newVal: string;
  timestamp: string;
}

export interface MathVerificationSummary {
  ext: number; // cents
  lt: number;  // cents
  exp: number; // cents
  k1: boolean; // line extensions == subtotal
  k2: boolean; // subtotal - disc + tax + ship + tip == grand
  k3: boolean; // sum of line totals == subtotal and each line item valid
  rowBad: number[]; // invalid line item indices
  disc: number; // cents discrepancy
  conf: number;
  badKeys: Set<string>;
}

interface AuditStoreState {
  // Document state
  doc: AuditDocState | null;
  origDoc: AuditDocState | null;
  documentId: string | null;
  loading: boolean;
  saving: boolean;

  // Selection & interaction
  selectedKey: string | null;
  hoveredKey: string | null;
  showBboxes: boolean;

  // Viewport / Canvas navigation
  zoom: number;
  pan: { x: number; y: number };

  // Audit history
  localEdits: LocalEditRecord[];

  // Actions
  initDocument: (response: DocumentResponse) => void;
  setLoading: (loading: boolean) => void;
  setSaving: (saving: boolean) => void;
  setSelectedKey: (key: string | null) => void;
  setHoveredKey: (key: string | null) => void;
  toggleBboxes: () => void;
  setShowBboxes: (show: boolean) => void;

  // Canvas zoom/pan actions
  setZoom: (zoom: number) => void;
  zoomIn: () => void;
  zoomOut: () => void;
  resetView: () => void;
  setPan: (pan: { x: number; y: number }) => void;

  // Document data manipulation
  updateField: (key: string, value: string) => void;
  updateCurrency: (currency: string) => void;
  updateLineItem: (
    lineIdx: number,
    prop: "d" | "q" | "u" | "t",
    value: string,
    autoCalcTotal?: boolean
  ) => void;
  addLineItem: () => void;
  removeLineItem: (index: number) => void;
  autoFixSubtotal: () => void;
  autoFixGrandTotal: () => void;
  setDocumentStatus: (status: DocumentStatus) => void;

  // Math helper
  getMathSummary: () => MathVerificationSummary;
}

export const useAuditStore = create<AuditStoreState>((set, get) => ({
  doc: null,
  origDoc: null,
  documentId: null,
  loading: true,
  saving: false,

  selectedKey: null,
  hoveredKey: null,
  showBboxes: true,

  zoom: 1.0,
  pan: { x: 0, y: 0 },

  localEdits: [],

  initDocument: (response: DocumentResponse) => {
    const state = mapDocumentToAuditState(response);
    set({
      doc: state,
      origDoc: JSON.parse(JSON.stringify(state)),
      documentId: response.document_id,
      loading: false,
      selectedKey: null,
      hoveredKey: null,
      localEdits: [],
      zoom: 1.0,
      pan: { x: 0, y: 0 },
    });
  },

  setLoading: (loading: boolean) => set({ loading }),
  setSaving: (saving: boolean) => set({ saving }),
  setSelectedKey: (selectedKey: string | null) => set({ selectedKey }),
  setHoveredKey: (hoveredKey: string | null) => set({ hoveredKey }),
  toggleBboxes: () => set((state) => ({ showBboxes: !state.showBboxes })),
  setShowBboxes: (showBboxes: boolean) => set({ showBboxes }),

  setZoom: (zoom: number) =>
    set({ zoom: Math.min(3.0, Math.max(0.5, Math.round(zoom * 100) / 100)) }),

  zoomIn: () =>
    set((state) => ({
      zoom: Math.min(3.0, Math.round((state.zoom + 0.2) * 100) / 100),
    })),

  zoomOut: () =>
    set((state) => ({
      zoom: Math.max(0.5, Math.round((state.zoom - 0.2) * 100) / 100),
    })),

  resetView: () => set({ zoom: 1.0, pan: { x: 0, y: 0 } }),

  setPan: (pan: { x: number; y: number }) => set({ pan }),

  updateField: (key: string, value: string) => {
    const { doc, origDoc } = get();
    if (!doc || !origDoc) return;

    const oldVal = origDoc.fields[key]?.v || "";
    const fieldLabel = doc.fields[key]?.label || key;

    const updatedDoc: AuditDocState = {
      ...doc,
      fields: {
        ...doc.fields,
        [key]: {
          ...doc.fields[key],
          v: value,
        },
      },
    };

    set((state) => {
      const filtered = state.localEdits.filter((e) => e.field !== fieldLabel);
      const newEdits =
        value !== oldVal
          ? [
              ...filtered,
              {
                field: fieldLabel,
                oldVal,
                newVal: value,
                timestamp: new Date().toLocaleTimeString(),
              },
            ]
          : filtered;

      return {
        doc: updatedDoc,
        localEdits: newEdits,
      };
    });
  },

  updateCurrency: (currency: string) => set((state) => state.doc ? { doc: { ...state.doc, currency } } : state),

  updateLineItem: (
    lineIdx: number,
    prop: "d" | "q" | "u" | "t",
    value: string,
    autoCalcTotal = true
  ) => {
    const { doc, origDoc } = get();
    if (!doc || !origDoc || !doc.lines[lineIdx]) return;

    const oldVal = origDoc.lines[lineIdx]?.[prop] || "";
    const newLines = [...doc.lines];
    const currentLine = { ...newLines[lineIdx], [prop]: value };

    // Auto-recalculate line total when quantity or unit price changes
    if (autoCalcTotal && (prop === "q" || prop === "u")) {
      const qty = parseFloat(prop === "q" ? value : currentLine.q) || 0;
      const unit = parseFloat(prop === "u" ? value : currentLine.u) || 0;
      currentLine.t = (qty * unit).toFixed(2);
    }

    newLines[lineIdx] = currentLine;

    const propLabel =
      prop === "d"
        ? "description"
        : prop === "q"
        ? "quantity"
        : prop === "u"
        ? "unit price"
        : "line total";
    const fieldName = `Line ${lineIdx + 1} ${propLabel}`;

    set((state) => {
      const filtered = state.localEdits.filter((e) => e.field !== fieldName);
      const newEdits =
        value !== oldVal
          ? [
              ...filtered,
              {
                field: fieldName,
                oldVal,
                newVal: value,
                timestamp: new Date().toLocaleTimeString(),
              },
            ]
          : filtered;

      return {
        doc: {
          ...doc,
          lines: newLines,
        },
        localEdits: newEdits,
      };
    });
  },

  addLineItem: () => {
    const { doc } = get();
    if (!doc) return;

    const newLine = {
      d: "New line item",
      q: "1",
      u: "0.00",
      t: "0.00",
      c: 1.0,
      bb: null,
    };

    set({
      doc: {
        ...doc,
        lines: [...doc.lines, newLine],
      },
      selectedKey: "l" + doc.lines.length,
    });
  },

  removeLineItem: (index: number) => {
    const { doc } = get();
    if (!doc || index < 0 || index >= doc.lines.length) return;

    const newLines = doc.lines.filter((_, i) => i !== index);
    set({
      doc: {
        ...doc,
        lines: newLines,
      },
      selectedKey: null,
    });
  },

  autoFixSubtotal: () => {
    const { doc, getMathSummary, updateField } = get();
    if (!doc) return;
    const math = getMathSummary();
    const correctSub = (math.lt / 100).toFixed(2);
    updateField("sub", correctSub);
  },

  autoFixGrandTotal: () => {
    const { doc, getMathSummary, updateField } = get();
    if (!doc) return;
    const math = getMathSummary();
    const correctGrand = (math.exp / 100).toFixed(2);
    updateField("grand", correctGrand);
  },

  setDocumentStatus: (status: DocumentStatus) => {
    const { doc } = get();
    if (!doc) return;
    set({
      doc: {
        ...doc,
        status,
      },
    });
  },

  getMathSummary: (): MathVerificationSummary => {
    const { doc } = get();
    if (!doc) {
      return {
        ext: 0,
        lt: 0,
        exp: 0,
        k1: false,
        k2: false,
        k3: false,
        rowBad: [],
        disc: 0,
        conf: 0.95,
        badKeys: new Set<string>(),
      };
    }

    const F = doc.fields;
    const c = (k: string) => cents(F[k]?.v);

    const ext = doc.lines.reduce(
      (s, l) => s + Math.round(parseFloat(l.q || "0") * cents(l.u)),
      0
    );
    const lt = doc.lines.reduce((s, l) => s + cents(l.t), 0);
    const exp = c("sub") - c("disc") + c("tax") + c("ship") + c("tip");

    const rowBad = doc.lines
      .map((l, i) =>
        Math.round(parseFloat(l.q || "0") * cents(l.u)) !== cents(l.t) ? i : -1
      )
      .filter((i) => i >= 0);

    const k1 = ext === c("sub");
    const k2 = exp === c("grand");
    const k3 = lt === c("sub") && rowBad.length === 0;

    const allConf = [
      ...Object.values(doc.fields).map((f) => f.c),
      ...doc.lines.map((l) => l.c),
    ];
    const conf = allConf.length ? Math.min(...allConf) : 0.95;
    const disc = Math.abs(exp - c("grand")) + Math.abs(ext - c("sub"));

    const badKeys = new Set<string>();
    if (!k1 || !k3) {
      badKeys.add("sub");
      doc.lines.forEach((_, i) => badKeys.add("l" + i));
    }
    if (!k2) {
      ["sub", "tax", "grand"].forEach((k) => badKeys.add(k));
    }

    return { ext, lt, exp, k1, k2, k3, rowBad, disc, conf, badKeys };
  },
}));
