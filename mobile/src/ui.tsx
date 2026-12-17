import React, { PropsWithChildren } from "react";
import { ActivityIndicator, Pressable, StyleProp, StyleSheet, Text, TextInput, TextInputProps, View, ViewStyle } from "react-native";
import { AppTheme } from "./theme";

export function Card({ children, theme, inset = false, style }: PropsWithChildren<{ theme: AppTheme; inset?: boolean; style?: StyleProp<ViewStyle> }>) {
  return <View style={[styles.card, { backgroundColor: theme.bg }, inset ? styles.inset : styles.raised, { shadowColor: theme.shadow }, style]}>{children}</View>;
}

export function Label({ children, theme, style }: PropsWithChildren<{ theme: AppTheme; style?: object }>) {
  return <Text style={[styles.label, { color: theme.muted }, style]}>{children}</Text>;
}

export function ActionButton({ theme, label, onPress, icon, primary = false, disabled = false, compact = false, danger = false }: {
  theme: AppTheme; label: string; onPress: () => void; icon?: React.ReactNode;
  primary?: boolean; disabled?: boolean; compact?: boolean; danger?: boolean;
}) {
  return <Pressable accessibilityRole="button" disabled={disabled} onPress={onPress} style={({ pressed }) => [styles.button, compact && styles.buttonCompact, { backgroundColor: primary ? theme.accent : theme.bg, opacity: disabled ? 0.55 : 1, borderColor: danger ? `${theme.err}66` : "transparent" }, !primary && styles.raised, { shadowColor: theme.shadow }, pressed && { transform: [{ scale: 0.98 }], opacity: 0.83 }]}>
    {icon}
    <Text style={[styles.buttonText, { color: primary ? theme.accentInk : danger ? theme.err : theme.ink }]}>{label}</Text>
  </Pressable>;
}

export function FieldInput({ theme, label, value, onChangeText, onFocus, selected = false, error = false, keyboardType, placeholder }: {
  theme: AppTheme; label: string; value: string; onChangeText: (text: string) => void;
  onFocus?: () => void; selected?: boolean; error?: boolean; keyboardType?: TextInputProps["keyboardType"]; placeholder?: string;
}) {
  return <View style={styles.field}>
    <View style={styles.fieldHeader}><Label theme={theme}>{label}</Label></View>
    <TextInput value={value} onChangeText={onChangeText} onFocus={onFocus} keyboardType={keyboardType}
      placeholder={placeholder} placeholderTextColor={theme.muted} selectionColor={theme.accent}
      style={[styles.input, { backgroundColor: theme.bg, color: theme.ink, borderColor: error ? theme.err : selected ? theme.accent : "transparent", shadowColor: theme.shadow }]} />
  </View>;
}

export function StatusPill({ theme, status }: { theme: AppTheme; status: string }) {
  const color = status === "VERIFIED" ? theme.ok : status === "REQUIRES_AUDIT" ? theme.warn : status === "REJECTED" ? theme.err : theme.accent;
  return <View style={[styles.pill, { borderColor: `${color}55`, backgroundColor: `${color}12` }]}><View style={[styles.dot, { backgroundColor: color }]} /><Text style={[styles.pillText, { color }]}>{status.replaceAll("_", " ").toLowerCase().replace(/^./, c => c.toUpperCase())}</Text></View>;
}

export function ScreenTitle({ theme, title, subtitle, trailing }: { theme: AppTheme; title: string; subtitle?: string; trailing?: React.ReactNode }) {
  return <View style={styles.screenTitle}><View style={{ flex: 1 }}><Text style={[styles.h1, { color: theme.ink }]}>{title}</Text>{subtitle ? <Text style={[styles.subtitle, { color: theme.muted }]}>{subtitle}</Text> : null}</View>{trailing}</View>;
}

export function SectionTitle({ theme, children, trailing }: PropsWithChildren<{ theme: AppTheme; trailing?: React.ReactNode }>) {
  return <View style={styles.sectionTitle}><Text style={[styles.h2, { color: theme.ink }]}>{children}</Text>{trailing}</View>;
}

export function CenterMessage({ theme, text, loading = false }: { theme: AppTheme; text: string; loading?: boolean }) {
  return <View style={styles.center}>{loading ? <ActivityIndicator color={theme.accent} /> : null}<Text style={[styles.subtitle, { color: theme.muted, textAlign: "center" }]}>{text}</Text></View>;
}

export const uiStyles = StyleSheet.create({ row: { flexDirection: "row", alignItems: "center" }, section: { gap: 12, marginBottom: 20 } });

const styles = StyleSheet.create({
  card: { borderRadius: 18, padding: 16 },
  raised: { shadowOffset: { width: 5, height: 5 }, shadowOpacity: 0.75, shadowRadius: 10, elevation: 5 },
  inset: { borderWidth: 1, borderColor: "rgba(100,110,130,.08)" },
  label: { fontSize: 13, fontWeight: "500" },
  button: { minHeight: 44, paddingHorizontal: 14, paddingVertical: 10, borderRadius: 12, flexDirection: "row", alignItems: "center", justifyContent: "center", gap: 8, borderWidth: 1 },
  buttonCompact: { minHeight: 36, paddingHorizontal: 11, paddingVertical: 7 },
  buttonText: { fontSize: 14, fontWeight: "600" },
  field: { gap: 6, flex: 1, minWidth: 125 },
  fieldHeader: { flexDirection: "row", alignItems: "center", justifyContent: "space-between" },
  input: { minHeight: 46, borderRadius: 12, borderWidth: 1.5, paddingHorizontal: 12, fontSize: 15, shadowOffset: { width: 2, height: 2 }, shadowOpacity: 0.28, shadowRadius: 5, elevation: 1 },
  pill: { borderRadius: 20, borderWidth: 1, paddingHorizontal: 10, paddingVertical: 5, flexDirection: "row", alignItems: "center", gap: 6, alignSelf: "flex-start" },
  pillText: { fontSize: 11, fontWeight: "700", textTransform: "capitalize" },
  dot: { width: 7, height: 7, borderRadius: 4 },
  screenTitle: { flexDirection: "row", alignItems: "center", gap: 12, marginBottom: 20 },
  h1: { fontSize: 25, lineHeight: 31, fontWeight: "700", letterSpacing: -0.4 },
  h2: { fontSize: 17, fontWeight: "700", letterSpacing: -0.2 },
  subtitle: { fontSize: 13, lineHeight: 19, marginTop: 4 },
  sectionTitle: { flexDirection: "row", alignItems: "center", justifyContent: "space-between", gap: 10 },
  center: { minHeight: 100, alignItems: "center", justifyContent: "center", gap: 10 },
});
