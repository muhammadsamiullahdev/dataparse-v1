"use client";

import React, { useEffect, useState } from "react";
import { getHealth } from "../../lib/api";

interface SidebarProps {
  currentView: "dash" | "audit";
  onNavigate: (view: "dash" | "audit") => void;
  auditQueueCount: number;
}

export function Sidebar({
  currentView,
  onNavigate,
  auditQueueCount,
}: SidebarProps) {
  const [theme, setTheme] = useState<"light" | "dark">("light");
  const [isHealthy, setIsHealthy] = useState<boolean>(true);

  useEffect(() => {
    try {
      const storedTheme = localStorage.getItem("dp-theme") as "light" | "dark" | null;
      const initial =
        storedTheme ||
        (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
      setTheme(initial);
      document.documentElement.dataset.theme = initial;
    } catch {
      // ignore in SSR
    }

    const checkHealth = async () => {
      try {
        const h = await getHealth();
        setIsHealthy(h.status === "healthy");
      } catch {
        setIsHealthy(false);
      }
    };

    checkHealth();
    const interval = setInterval(checkHealth, 8000);
    return () => clearInterval(interval);
  }, []);

  const toggleTheme = () => {
    const next = theme === "dark" ? "light" : "dark";
    setTheme(next);
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem("dp-theme", next);
    } catch {
      // storage disabled
    }
  };

  return (
    <aside className="raise">
      <div className="brand">
        <i>D</i>DataParse
      </div>

      <button
        type="button"
        className="btn nav"
        aria-current={currentView === "dash" ? "page" : undefined}
        onClick={() => onNavigate("dash")}
      >
        <svg className="i" viewBox="0 0 24 24">
          <rect x="3" y="3" width="7" height="9" />
          <rect x="14" y="3" width="7" height="5" />
          <rect x="14" y="12" width="7" height="9" />
          <rect x="3" y="16" width="7" height="5" />
        </svg>
        Documents
      </button>

      <button
        type="button"
        className="btn nav"
        aria-current={currentView === "audit" ? "page" : undefined}
        onClick={() => onNavigate("audit")}
      >
        <svg className="i" viewBox="0 0 24 24">
          <path d="M9 11l3 3 8-8" />
          <path d="M20 12v7a2 2 0 01-2 2H6a2 2 0 01-2-2V5a2 2 0 012-2h9" />
        </svg>
        Audit queue
        <span className="count">{auditQueueCount}</span>
      </button>

      <div className="spacer" />

      {!isHealthy && (
        <div className="health inset">
          <span
            className="dot"
            style={{
              background: "var(--err)",
              boxShadow: "0 0 0 3px color-mix(in srgb, var(--err) 25%, transparent)",
            }}
          />
          <span>Backend not connected</span>
        </div>
      )}

      <button
        type="button"
        className="btn"
        onClick={toggleTheme}
        aria-label="Switch colour theme"
      >
        <svg className="i" viewBox="0 0 24 24">
          {theme === "dark" ? (
            <>
              <circle cx="12" cy="12" r="4" />
              <path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
            </>
          ) : (
            <path d="M21 12.8A9 9 0 1111.2 3a7 7 0 009.8 9.8z" />
          )}
        </svg>
        <span>{theme === "dark" ? "Light mode" : "Dark mode"}</span>
      </button>
    </aside>
  );
}
