import React, { useCallback, useEffect, useState } from "react";
import { Pressable, StatusBar, StyleSheet, Text, View } from "react-native";
import { SafeAreaProvider, useSafeAreaInsets } from "react-native-safe-area-context";
import AsyncStorage from "@react-native-async-storage/async-storage";
import { ClipboardCheck, Files } from "lucide-react-native";
import { getDocuments } from "./src/api";
import { AuditScreen } from "./src/AuditScreen";
import { DashboardScreen } from "./src/DashboardScreen";
import { AppTheme, ThemeMode, themes } from "./src/theme";

function DataParseApp() {
  const [mode, setMode] = useState<ThemeMode>("light");
  const [view, setView] = useState<"documents" | "audit">("documents");
  const [activeDocument, setActiveDocument] = useState<string | null>(null);
  const [auditCount, setAuditCount] = useState(0);
  const [message, setMessage] = useState("");
  const insets = useSafeAreaInsets();
  const theme: AppTheme = themes[mode];

  useEffect(() => {
    AsyncStorage.getItem("dp-theme").then(saved => {
      if (saved === "dark" || saved === "light") setMode(saved);
    }).catch(() => undefined);
  }, []);

  const toast = useCallback((text: string) => {
    setMessage(text);
    const timer = setTimeout(() => setMessage(""), 2800);
    return () => clearTimeout(timer);
  }, []);
  const toggleTheme = async () => {
    const next = mode === "dark" ? "light" : "dark";
    setMode(next);
    try { await AsyncStorage.setItem("dp-theme", next); } catch { /* Theme remains applied for this session. */ }
  };
  const openDocument = (id: string) => { setActiveDocument(id); setView("audit"); };
  const showDashboard = () => { setView("documents"); setActiveDocument(null); };
  const openAuditQueue = async () => {
    try {
      const queued = await getDocuments("REQUIRES_AUDIT");
      const first = queued.documents[0];
      if (first) { openDocument(first.document_id); return; }
      const any = await getDocuments();
      if (any.documents[0]) { openDocument(any.documents[0].document_id); return; }
      setView("documents");
      toast("No documents in the audit queue. Upload a document to start.");
    } catch (error) {
      setView("documents");
      toast(error instanceof Error ? error.message : "Could not load the audit queue.");
    }
  };

  return <View style={[styles.root, { backgroundColor: theme.bg }]}>
    <StatusBar barStyle={mode === "dark" ? "light-content" : "dark-content"} />
    <View style={{ flex: 1 }}>
      {view === "documents" || !activeDocument ? <DashboardScreen theme={theme} themeMode={mode} onToggleTheme={() => void toggleTheme()} onOpenDocument={openDocument} onOpenAudit={() => void openAuditQueue()} onAuditCount={setAuditCount} toast={toast} /> : <AuditScreen key={activeDocument} documentId={activeDocument} theme={theme} onBack={showDashboard} toast={toast} onStatusChanged={() => undefined} />}
    </View>
    <View style={[styles.tabBar, { paddingBottom: Math.max(insets.bottom, 8), backgroundColor: theme.bg, borderTopColor: theme.border, shadowColor: theme.shadow }]}>
      <Pressable accessibilityRole="tab" accessibilityState={{ selected: view === "documents" }} onPress={showDashboard} style={styles.tab}>
        <Files size={19} color={view === "documents" ? theme.accent : theme.muted} />
        <Text style={[styles.tabLabel, { color: view === "documents" ? theme.accent : theme.muted }]}>Documents</Text>
      </Pressable>
      <Pressable accessibilityRole="tab" accessibilityState={{ selected: view === "audit" }} onPress={() => void openAuditQueue()} style={styles.tab}>
        <View><ClipboardCheck size={19} color={view === "audit" ? theme.accent : theme.muted} />{auditCount > 0 && <View style={[styles.countDot, { backgroundColor: theme.warn }]} />}</View>
        <Text style={[styles.tabLabel, { color: view === "audit" ? theme.accent : theme.muted }]}>Audit queue{auditCount > 0 ? ` · ${auditCount}` : ""}</Text>
      </Pressable>
    </View>
    {message ? <View pointerEvents="none" accessibilityLiveRegion="polite" style={[styles.toast, { backgroundColor: theme.ink, bottom: 76 + Math.max(insets.bottom, 8) }]}><Text style={{ color: theme.bg, fontSize: 13, fontWeight: "600", textAlign: "center" }}>{message}</Text></View> : null}
  </View>;
}

export default function App() {
  return <SafeAreaProvider><DataParseApp /></SafeAreaProvider>;
}

const styles = StyleSheet.create({
  root: { flex: 1 },
  tabBar: { minHeight: 58, flexDirection: "row", justifyContent: "space-around", alignItems: "center", borderTopWidth: 1, paddingTop: 8, shadowOffset: { width: 0, height: -3 }, shadowOpacity: 0.12, shadowRadius: 8, elevation: 8 },
  tab: { flex: 1, alignItems: "center", justifyContent: "center", gap: 3, minHeight: 42 },
  tabLabel: { fontSize: 11, fontWeight: "600" },
  countDot: { position: "absolute", width: 7, height: 7, borderRadius: 4, right: -3, top: -2 },
  toast: { position: "absolute", left: 22, right: 22, paddingVertical: 13, paddingHorizontal: 16, borderRadius: 14, shadowColor: "#000", shadowOpacity: 0.18, shadowRadius: 10, shadowOffset: { width: 0, height: 4 }, elevation: 8 },
});
