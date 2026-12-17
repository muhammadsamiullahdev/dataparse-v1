import React, { useCallback, useEffect, useMemo, useState } from "react";
import { ActivityIndicator, Image, Pressable, ScrollView, Text, useWindowDimensions, View } from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import { AlertTriangle, ArrowLeft, Calculator, Check, CheckCircle2, Download, Eye, EyeOff, FileText, Plus, RotateCcw, Trash2, ZoomIn, ZoomOut } from "lucide-react-native";
import { API_BASE, AuditLog, BoundingBox, cents, EditableDocument, EditableLine, fmt, getAuditHistory, getDocument, mapDocument, reverifyDocument, shareExport, submitAudit, updateLineItems } from "./api";
import { ActionButton, Card, CenterMessage, FieldInput, Label, ScreenTitle, SectionTitle, StatusPill } from "./ui";
import { AppTheme } from "./theme";
import { CURRENCIES, currencySymbol } from "./currency";

const fieldKeys = ["vendor", "inv", "date", "sub", "disc", "tax", "ship", "tip", "grand"] as const;
const backendField: Record<string, string> = { vendor: "vendor_name", inv: "invoice_number", date: "invoice_date", sub: "subtotal", disc: "discount_amount", tax: "tax_amount", ship: "shipping_amount", tip: "tip_amount", grand: "grand_total" };
const fieldRows = [["vendor"], ["inv", "date"], ["sub", "disc"], ["tax", "ship"], ["tip", "grand"]];
type MathSummary = { ext: number; lineTotal: number; expected: number; k1: boolean; k2: boolean; k3: boolean; rowBad: number[]; discrepancy: number; confidence: number };

export function AuditScreen({ documentId, theme, onBack, toast, onStatusChanged }: {
  documentId: string; theme: AppTheme; onBack: () => void; toast: (message: string) => void; onStatusChanged: () => void;
}) {
  const [doc, setDoc] = useState<EditableDocument | null>(null);
  const [original, setOriginal] = useState<EditableDocument | null>(null);
  const [history, setHistory] = useState<AuditLog[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [showBoxes, setShowBoxes] = useState(true);
  const [zoom, setZoom] = useState(1);
  const [aspect, setAspect] = useState(0.7);
  const [viewerWidth, setViewerWidth] = useState(0);
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [exporting, setExporting] = useState<string | null>(null);
  const [currencyOptionsOpen, setCurrencyOptionsOpen] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const { width: screenWidth } = useWindowDimensions();
  const insets = useSafeAreaInsets();
  const imageWidth = Math.min(viewerWidth || screenWidth - 70, 480) * zoom;
  const imageHeight = imageWidth / aspect;
  const isPdf = doc?.file.toLowerCase().endsWith(".pdf") || false;

  const load = useCallback(async () => {
    try {
      setLoading(true); setError(null);
      const [response, logs] = await Promise.all([getDocument(documentId), getAuditHistory(documentId)]);
      const mapped = mapDocument(response);
      setDoc(mapped); setOriginal(JSON.parse(JSON.stringify(mapped)) as EditableDocument); setHistory(logs);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Could not load this document.");
    } finally { setLoading(false); }
  }, [documentId]);
  useEffect(() => { void load(); }, [load]);

  const math: MathSummary = useMemo(() => {
    if (!doc) return { ext: 0, lineTotal: 0, expected: 0, k1: false, k2: false, k3: false, rowBad: [], discrepancy: 0, confidence: 0.95 };
    const values = doc.fields;
    const ext = doc.lines.reduce((sum, line) => sum + Math.round((Number.parseFloat(line.q) || 0) * cents(line.u)), 0);
    const lineTotal = doc.lines.reduce((sum, line) => sum + cents(line.t), 0);
    const expected = cents(values.sub?.v) - cents(values.disc?.v) + cents(values.tax?.v) + cents(values.ship?.v) + cents(values.tip?.v);
    const rowBad = doc.lines.map((line, index) => Math.round((Number.parseFloat(line.q) || 0) * cents(line.u)) !== cents(line.t) ? index : -1).filter(index => index >= 0);
    const k1 = ext === cents(values.sub?.v);
    const k2 = expected === cents(values.grand?.v);
    const k3 = lineTotal === cents(values.sub?.v) && rowBad.length === 0;
    const confidence = Math.min(...Object.values(values).map(field => field.c), ...doc.lines.map(line => line.c));
    return { ext, lineTotal, expected, k1, k2, k3, rowBad, discrepancy: Math.abs(expected - cents(values.grand?.v)) + Math.abs(ext - cents(values.sub?.v)), confidence };
  }, [doc]);

  const localEdits = useMemo(() => {
    if (!doc || !original) return [] as Array<{ field: string; old: string; value: string }>;
    const edits: Array<{ field: string; old: string; value: string }> = [];
    for (const key of fieldKeys) if (doc.fields[key].v !== original.fields[key].v) edits.push({ field: doc.fields[key].label, old: original.fields[key].v, value: doc.fields[key].v });
    doc.lines.forEach((line, index) => {
      const before = original.lines[index];
      if (!before) { edits.push({ field: `Line ${index + 1}`, old: "(new)", value: line.d }); return; }
      const props = [["d", "description"], ["q", "quantity"], ["u", "unit price"], ["t", "line total"]] as const;
      for (const [key, label] of props) if (line[key] !== before[key]) edits.push({ field: `Line ${index + 1} ${label}`, old: before[key], value: line[key] });
    });
    if (original.lines.length > doc.lines.length) edits.push({ field: "Line items", old: `${original.lines.length} rows`, value: `${doc.lines.length} rows` });
    return edits;
  }, [doc, original]);

  const updateField = (key: string, value: string) => setDoc(current => current ? { ...current, fields: { ...current.fields, [key]: { ...current.fields[key], v: value } } } : current);
  const updateCurrency = (currency: string) => setDoc(current => current ? { ...current, currency } : current);
  const updateLine = (index: number, key: keyof Pick<EditableLine, "d" | "q" | "u" | "t">, value: string) => setDoc(current => {
    if (!current) return current;
    const lines = [...current.lines];
    const line = { ...lines[index], [key]: value };
    if (key === "q" || key === "u") line.t = ((Number.parseFloat(key === "q" ? value : line.q) || 0) * (Number.parseFloat(key === "u" ? value : line.u) || 0)).toFixed(2);
    lines[index] = line;
    return { ...current, lines };
  });

  const syncSubtotal = () => { if (doc) updateField("sub", (math.ext / 100).toFixed(2)); };
  const syncGrand = () => { if (doc) updateField("grand", (math.expected / 100).toFixed(2)); };
  const addLine = () => setDoc(current => current ? { ...current, lines: [...current.lines, { d: "New line item", q: "1", u: "0.00", t: "0.00", c: 1, bb: null }] } : current);
  const removeLine = (index: number) => setDoc(current => current ? { ...current, lines: current.lines.filter((_, i) => i !== index) } : current);

  const save = async () => {
    if (!doc || !original) return;
    setSaving(true);
    try {
      for (const key of fieldKeys) if (doc.fields[key].v !== original.fields[key].v) await submitAudit(doc.id, backendField[key], String(doc.fields[key].v));
      if (doc.currency !== original.currency) await submitAudit(doc.id, "currency", doc.currency);
      const linesChanged = doc.lines.length !== original.lines.length || doc.lines.some((line, index) => {
        const before = original.lines[index];
        return !before || line.d !== before.d || line.q !== before.q || line.u !== before.u || line.t !== before.t;
      });
      if (linesChanged) await updateLineItems(doc.id, doc.lines.map(line => ({ description: line.d || "Item", quantity: Number.parseFloat(line.q) || 1, unit_price: Number.parseFloat(line.u) || 0, total_price: Number.parseFloat(line.t) || 0, confidence: line.c, bounding_box: line.bb })));
      const verified = await reverifyDocument(doc.id);
      const mapped = mapDocument(verified);
      setDoc(mapped); setOriginal(JSON.parse(JSON.stringify(mapped)) as EditableDocument); setHistory(await getAuditHistory(doc.id)); onStatusChanged();
      toast(verified.math_verified && verified.status === "VERIFIED" ? "Saved. All three financial checks passed." : "Saved. This document still requires audit.");
    } catch (caught) { toast(caught instanceof Error ? caught.message : "Could not save corrections."); }
    finally { setSaving(false); }
  };
  const exportOne = async (kind: "json" | "excel" | "csv") => {
    if (!doc) return;
    setExporting(kind);
    try { await shareExport(doc.id, kind); toast(`${kind.toUpperCase()} export is ready to share.`); }
    catch (caught) { toast(caught instanceof Error ? caught.message : "Export failed."); }
    finally { setExporting(null); }
  };

  if (loading) return <View style={{ flex: 1, backgroundColor: theme.bg, padding: 22, paddingTop: Math.max(insets.top, 8) + 12 }}><ActionButton theme={theme} label="Back to documents" onPress={onBack} icon={<ArrowLeft size={16} color={theme.ink} />} /><CenterMessage theme={theme} text="Loading document audit…" loading /></View>;
  if (!doc || !original) return <View style={{ flex: 1, backgroundColor: theme.bg, padding: 22, paddingTop: Math.max(insets.top, 8) + 12 }}><ActionButton theme={theme} label="Back to documents" onPress={onBack} icon={<ArrowLeft size={16} color={theme.ink} />} /><CenterMessage theme={theme} text={error || "Document could not be loaded."} /></View>;

  const imageUrl = `${API_BASE}/documents/${doc.id}/file`;
  const boxes: Array<{ key: string; box: BoundingBox }> = fieldKeys.filter(key => doc.fields[key]?.bb).map(key => ({ key, box: doc.fields[key].bb! }));
  doc.lines.forEach((line, index) => { if (line.bb) boxes.push({ key: `l${index}`, box: line.bb }); });
  const selectLabel = (key: string) => setSelected(key);
  const selectedSummary = selected?.startsWith("l")
    ? `Line item ${Number(selected.slice(1)) + 1} · ${doc.lines[Number(selected.slice(1))]?.d || "Item"}`
    : selected ? `${doc.fields[selected]?.label || selected} · ${doc.fields[selected]?.v || "empty"}` : null;
  const checkRow = (ok: boolean, title: string, description: string, fix?: () => void, fixLabel?: string) => <View style={{ flexDirection: "row", gap: 10, alignItems: "flex-start" }}><View style={{ width: 23, height: 23, borderRadius: 12, backgroundColor: `${ok ? theme.ok : theme.err}18`, alignItems: "center", justifyContent: "center" }}>{ok ? <Check size={14} color={theme.ok} /> : <AlertTriangle size={13} color={theme.err} />}</View><View style={{ flex: 1, gap: 4 }}><Text style={{ color: theme.ink, fontWeight: "700", fontSize: 13 }}>{title}</Text><Text style={{ color: theme.muted, fontSize: 11, lineHeight: 16 }}>{description}</Text>{!ok && fix && <Pressable onPress={fix} style={{ flexDirection: "row", alignItems: "center", gap: 4, marginTop: 4 }}><Calculator size={12} color={theme.accent} /><Text style={{ color: theme.accent, fontWeight: "700", fontSize: 11 }}>{fixLabel}</Text></Pressable>}</View></View>;

  return <ScrollView style={{ flex: 1 }} contentContainerStyle={{ backgroundColor: theme.bg, paddingHorizontal: 18, paddingTop: Math.max(insets.top, 8) + 8, paddingBottom: 30, gap: 16 }} keyboardShouldPersistTaps="handled">
    <ActionButton compact theme={theme} label="Back to documents" onPress={onBack} icon={<ArrowLeft size={15} color={theme.ink} />} />
    <ScreenTitle theme={theme} title={doc.file} subtitle={`${doc.fields.vendor.v || "Vendor not identified"} · Two-Stage OCR + LLM · Spatial alignment`} trailing={<StatusPill theme={theme} status={doc.status} />} />

    <Card theme={theme} style={{ padding: 15 }}>
      <View style={{ flexDirection: "row", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
        <View><Text style={{ color: theme.ink, fontWeight: "700", fontSize: 15 }}>Receipt canvas</Text><Text style={{ color: theme.muted, fontSize: 11, marginTop: 3 }}>{boxes.length} mapped fields · select a region to inspect</Text></View>
        <View style={{ flexDirection: "row", gap: 3 }}>
          <Pressable accessibilityLabel="Zoom out" onPress={() => setZoom(value => Math.max(0.7, value - 0.15))} style={{ padding: 7 }}><ZoomOut size={17} color={theme.ink} /></Pressable>
          <Pressable accessibilityLabel="Reset zoom" onPress={() => setZoom(1)} style={{ padding: 7 }}><RotateCcw size={16} color={theme.ink} /></Pressable>
          <Pressable accessibilityLabel="Zoom in" onPress={() => setZoom(value => Math.min(1.8, value + 0.15))} style={{ padding: 7 }}><ZoomIn size={17} color={theme.ink} /></Pressable>
        </View>
      </View>
      <View onLayout={event => setViewerWidth(event.nativeEvent.layout.width)} style={{ overflow: "hidden", borderRadius: 10, alignItems: "center", backgroundColor: theme.bg, padding: 4 }}>
        {viewerWidth > 0 ? <ScrollView horizontal showsHorizontalScrollIndicator={zoom > 1} contentContainerStyle={{ alignItems: "center", justifyContent: "center", minWidth: viewerWidth - 8 }}>
          <View style={{ width: imageWidth, height: imageHeight, backgroundColor: theme.paper, overflow: "hidden", borderRadius: 7 }}>
            {!isPdf && <Image source={{ uri: imageUrl }} resizeMode="stretch" onLoad={event => { const { width, height } = event.nativeEvent.source; if (width && height) setAspect(width / height); }} onError={() => setError("The receipt image could not be loaded.")} style={{ width: imageWidth, height: imageHeight, position: "absolute" }} />}
            {(!doc.fields.vendor.bb && doc.lines.every(line => !line.bb) && !isPdf) && <View pointerEvents="none" style={{ flex: 1, padding: 18, alignItems: "center", justifyContent: "center" }}><Text style={{ color: theme.paperInk, fontSize: 17, fontWeight: "700", textAlign: "center" }}>{original.fields.vendor.v || "Receipt preview"}</Text><Text style={{ color: theme.paperInk, fontSize: 10, marginTop: 8 }}>Items · subtotal · tax · total</Text></View>}
            {isPdf && <View style={{ flex: 1, alignItems: "center", justifyContent: "center", padding: 20 }}><FileText size={32} color="#6b7280" /><Text style={{ color: "#3f4652", fontWeight: "700", marginTop: 10 }}>PDF document</Text><Text style={{ color: "#6b7280", fontSize: 12, textAlign: "center", marginTop: 5 }}>The document is ready for review, but PDF page rendering is not available in this first mobile build.</Text></View>}
            {showBoxes && boxes.map(({ key, box }) => {
              const left = box[1] / 1000 * imageWidth; const top = box[2] / 1000 * imageHeight; const width = Math.max(12, (box[3] - box[1]) / 1000 * imageWidth); const height = Math.max(9, (box[4] - box[2]) / 1000 * imageHeight);
              const bad = key === "sub" ? !math.k1 || !math.k3 : key === "grand" ? !math.k2 : key.startsWith("l") ? math.rowBad.includes(Number(key.slice(1))) : false;
              const color = selected === key ? theme.accent : bad ? theme.err : "#5b667a";
              return <Pressable key={key} accessibilityRole="button" accessibilityLabel={`Select ${key}`} onPress={() => selectLabel(key)} style={{ position: "absolute", left, top, width, height, minWidth: 19, minHeight: 14, borderWidth: selected === key ? 2.5 : 1.2, borderColor: color, backgroundColor: selected === key ? `${theme.accent}35` : bad ? `${theme.err}14` : "rgba(90,100,120,.08)" }} />;
            })}
          </View>
        </ScrollView> : <View style={{ height: 170, alignItems: "center", justifyContent: "center" }}><ActivityIndicator color={theme.accent} /></View>}
      </View>
      {selectedSummary ? <Text style={{ color: theme.accent, fontSize: 11, fontWeight: "600", marginTop: 8 }}>Selected · {selectedSummary}</Text> : null}
      <Pressable onPress={() => setShowBoxes(value => !value)} style={{ flexDirection: "row", alignItems: "center", gap: 6, alignSelf: "flex-start", marginTop: 10 }}>{showBoxes ? <Eye size={15} color={theme.accent} /> : <EyeOff size={15} color={theme.muted} />}<Text style={{ color: theme.accent, fontSize: 12, fontWeight: "600" }}>{showBoxes ? "Hide mapped regions" : "Show mapped regions"}</Text></Pressable>
    </Card>

    <Card theme={theme} style={{ gap: 16 }}>
      <SectionTitle theme={theme}>Vendor and invoice</SectionTitle>
      {fieldRows.map((row, rowIndex) => <View key={`fields-${rowIndex}`} style={{ flexDirection: "row", flexWrap: "wrap", gap: 12 }}>
        {row.map(key => <View key={key} style={{ flex: key === "vendor" ? 1 : row.length > 1 ? 1 : 1, minWidth: key === "vendor" ? "100%" : 130 }}>
          <FieldInput theme={theme} label={key === "sub" || key === "disc" || key === "tax" || key === "ship" || key === "tip" || key === "grand" ? `${doc.fields[key].label} (${currencySymbol(doc.currency)})` : doc.fields[key].label} value={doc.fields[key].v} onChangeText={value => updateField(key, value)} onFocus={() => setSelected(key)} selected={selected === key} keyboardType={key === "sub" || key === "disc" || key === "tax" || key === "ship" || key === "tip" || key === "grand" ? "decimal-pad" : "default"} />
          <Text style={{ color: doc.fields[key].c < 0.85 ? theme.warn : theme.muted, fontSize: 10, marginTop: 4 }}>{doc.fields[key].c < 0.85 ? "Low confidence · " : "Confidence · "}{doc.fields[key].c.toFixed(2)}</Text>
        </View>)}
      </View>)}
    </Card>

    <Card theme={theme} style={{ gap: 14 }}>
      <SectionTitle theme={theme} trailing={<ActionButton compact theme={theme} label="Add row" onPress={addLine} icon={<Plus size={14} color={theme.ink} />} />}>Line items</SectionTitle>
      {doc.lines.length === 0 ? <Text style={{ color: theme.muted, fontSize: 13 }}>No line items were extracted.</Text> : doc.lines.map((line, index) => {
        const lineBad = math.rowBad.includes(index);
        return <View key={`line-${index}`} style={{ gap: 9, padding: 12, borderRadius: 14, backgroundColor: theme.bg, borderWidth: selected === `l${index}` || lineBad ? 1 : 0, borderColor: lineBad ? `${theme.err}70` : theme.accent, ...(theme.mode === "light" ? { shadowColor: theme.shadow, shadowOffset: { width: 2, height: 2 }, shadowOpacity: 0.55, shadowRadius: 4, elevation: 2 } : {}) }}>
          <View style={{ flexDirection: "row", alignItems: "center", gap: 8 }}><Pressable style={{ flex: 1 }} onPress={() => setSelected(`l${index}`)}><Text style={{ color: theme.ink, fontWeight: "700", fontSize: 12 }}>Line item {index + 1}</Text></Pressable><Text style={{ color: line.c < 0.85 ? theme.warn : theme.muted, fontSize: 10 }}>{line.c.toFixed(2)}</Text><Pressable accessibilityLabel={`Remove line ${index + 1}`} onPress={() => removeLine(index)} style={{ padding: 5 }}><Trash2 size={15} color={theme.err} /></Pressable></View>
          <FieldInput theme={theme} label="Description" value={line.d} onChangeText={value => updateLine(index, "d", value)} onFocus={() => setSelected(`l${index}`)} selected={selected === `l${index}`} />
          <View style={{ flexDirection: "row", gap: 8 }}>
            <FieldInput theme={theme} label="Qty" value={line.q} onChangeText={value => updateLine(index, "q", value)} keyboardType="decimal-pad" onFocus={() => setSelected(`l${index}`)} />
            <FieldInput theme={theme} label={`Unit price (${currencySymbol(doc.currency)})`} value={line.u} onChangeText={value => updateLine(index, "u", value)} keyboardType="decimal-pad" onFocus={() => setSelected(`l${index}`)} />
            <FieldInput theme={theme} label={`Line total (${currencySymbol(doc.currency)})`} value={line.t} onChangeText={value => updateLine(index, "t", value)} keyboardType="decimal-pad" error={lineBad} onFocus={() => setSelected(`l${index}`)} />
          </View>
        </View>;
      })}
    </Card>

    <Card theme={theme} style={{ gap: 13 }}>
      <SectionTitle theme={theme} trailing={<Pressable accessibilityRole="button" accessibilityLabel={`Currency ${doc.currency}`} accessibilityState={{ expanded: currencyOptionsOpen }} onPress={() => setCurrencyOptionsOpen(value => !value)} style={{ flexDirection: "row", alignItems: "center", gap: 6, borderWidth: 1, borderColor: theme.border, borderRadius: 9, paddingHorizontal: 10, paddingVertical: 7, backgroundColor: theme.bg }}><Text style={{ color: theme.ink, fontSize: 12, fontWeight: "700" }}>{doc.currency} ({currencySymbol(doc.currency)})</Text><Text style={{ color: theme.muted }}>⌄</Text></Pressable>}>Financial checks</SectionTitle>
      {currencyOptionsOpen && <View style={{ alignSelf: "flex-end", backgroundColor: theme.highlight, borderWidth: 1, borderColor: theme.border, borderRadius: 10, overflow: "hidden", minWidth: 150 }}>
        {CURRENCIES.map(code => <Pressable key={code} accessibilityRole="button" accessibilityState={{ selected: doc.currency === code }} onPress={() => { updateCurrency(code); setCurrencyOptionsOpen(false); }} style={{ paddingHorizontal: 12, paddingVertical: 9, backgroundColor: doc.currency === code ? `${theme.accent}20` : theme.highlight }}><Text style={{ color: theme.ink, fontSize: 13 }}>{code} ({currencySymbol(code)})</Text></Pressable>)}
      </View>}
      {checkRow(math.k1, "Line items add up to subtotal", `Qty × unit price = ${fmt(math.ext, doc.currency)} · subtotal = ${fmt(cents(doc.fields.sub.v), doc.currency)}`, !math.k1 && math.ext > 0 ? syncSubtotal : undefined, `Sync subtotal to ${fmt(math.ext, doc.currency)}`)}
      {checkRow(math.k3, "Line totals match their rows", `Sum of line totals = ${fmt(math.lineTotal, doc.currency)}${math.rowBad.length ? ` · mismatch on line ${math.rowBad.map(index => index + 1).join(", ")}` : ""}`)}
      {checkRow(math.k2, "Subtotal − discount + tax + fees + tip = grand total", `Expected ${fmt(math.expected, doc.currency)} · grand total = ${fmt(cents(doc.fields.grand.v), doc.currency)}`, !math.k2 && math.expected > 0 ? syncGrand : undefined, `Fix total to ${fmt(math.expected, doc.currency)}`)}
      <View style={{ height: 1, backgroundColor: theme.border, marginVertical: 1 }} />
      <View style={{ flexDirection: "row", justifyContent: "space-between", gap: 12 }}>
        <View><Label theme={theme}>Discrepancy</Label><Text style={{ color: math.discrepancy === 0 ? theme.ok : theme.err, fontSize: 22, fontWeight: "700", marginTop: 3 }}>{fmt(math.discrepancy, doc.currency)}</Text></View>
        <View style={{ alignItems: "flex-end" }}><Label theme={theme}>Confidence · needs ≥ 0.85</Label><Text style={{ color: math.confidence >= 0.85 ? theme.ok : theme.warn, fontSize: 22, fontWeight: "700", marginTop: 3 }}>{math.confidence.toFixed(2)}</Text></View>
      </View>
    </Card>

    <View style={{ gap: 9 }}>
      <ActionButton theme={theme} label={saving ? "Saving and re-verifying…" : "Save and re-verify"} onPress={() => void save()} primary disabled={saving} icon={saving ? <ActivityIndicator size="small" color={theme.accentInk} /> : <CheckCircle2 size={17} color={theme.accentInk} />} />
      <View style={{ flexDirection: "row", flexWrap: "wrap", gap: 8 }}>{(["json", "excel", "csv"] as const).map(kind => <ActionButton compact key={kind} theme={theme} label={kind === "excel" ? "Export Excel" : `Export ${kind.toUpperCase()}`} onPress={() => void exportOne(kind)} disabled={exporting !== null} icon={<Download size={14} color={theme.ink} />} />)}</View>
    </View>

    <Card theme={theme} style={{ gap: 10 }}>
      <SectionTitle theme={theme}>Correction history</SectionTitle>
      {history.length === 0 && localEdits.length === 0 ? <Text style={{ color: theme.muted, fontSize: 12 }}>No corrections yet.</Text> : null}
      {history.map(log => <View key={log.log_id} style={{ flexDirection: "row", flexWrap: "wrap", gap: 5, alignItems: "center" }}><Text style={{ color: theme.muted, fontSize: 11 }}>{log.field_modified}:</Text>{log.old_value ? <Text style={{ color: theme.muted, fontSize: 11, textDecorationLine: "line-through" }}>{log.old_value}</Text> : null}<Text style={{ color: theme.muted }}>→</Text><Text style={{ color: theme.ink, fontSize: 11, fontWeight: "700" }}>{log.new_value || ""}</Text><Text style={{ color: theme.muted, fontSize: 10, marginLeft: "auto" }}>{new Date(log.modified_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</Text></View>)}
      {localEdits.map((edit, index) => <View key={`local-${index}`} style={{ flexDirection: "row", flexWrap: "wrap", gap: 5, alignItems: "center" }}><Text style={{ color: theme.muted, fontSize: 11 }}>{edit.field}:</Text><Text style={{ color: theme.muted, fontSize: 11, textDecorationLine: "line-through" }}>{edit.old}</Text><Text style={{ color: theme.muted }}>→</Text><Text style={{ color: theme.accent, fontSize: 11, fontWeight: "700" }}>{edit.value}</Text><Text style={{ color: theme.muted, fontSize: 10, marginLeft: "auto" }}>(current edit)</Text></View>)}
    </Card>
  </ScrollView>;
}
