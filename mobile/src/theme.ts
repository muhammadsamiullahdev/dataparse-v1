export type ThemeMode = "light" | "dark";
export type AppTheme = {
  mode: ThemeMode; bg: string; shadow: string; highlight: string; ink: string;
  muted: string; accent: string; accentInk: string; ok: string; warn: string;
  err: string; paper: string; paperInk: string; border: string;
};

export const themes: Record<ThemeMode, AppTheme> = {
  light: {
    mode: "light", bg: "#e3e8f0", shadow: "#bcc3d1", highlight: "#ffffff",
    ink: "#27303f", muted: "#5b667a", accent: "#3f5fe0", accentInk: "#ffffff",
    ok: "#14805a", warn: "#a4660a", err: "#c23a3a", paper: "#f7f5ef",
    paperInk: "#2b2b2b", border: "rgba(104, 116, 138, 0.18)",
  },
  dark: {
    mode: "dark", bg: "#262b36", shadow: "#171a21", highlight: "#353c4a",
    ink: "#e6eaf3", muted: "#a0a9bc", accent: "#8ea4ff", accentInk: "#141a33",
    ok: "#4fd1a1", warn: "#f0b254", err: "#ff8383", paper: "#d9d6cc",
    paperInk: "#262626", border: "rgba(186, 197, 216, 0.14)",
  },
};
