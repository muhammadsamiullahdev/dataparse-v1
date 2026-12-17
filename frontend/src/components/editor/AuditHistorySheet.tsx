"use client";

import React, { useEffect, useState } from "react";
import { AuditLogResponse } from "../../lib/types";
import { getAuditHistory } from "../../lib/api";

interface AuditHistorySheetProps {
  documentId: string;
  localEdits: Array<{ field: string; oldVal: string; newVal: string }>;
}

export function AuditHistorySheet({
  documentId,
  localEdits,
}: AuditHistorySheetProps) {
  const [history, setHistory] = useState<AuditLogResponse[]>([]);
  const [loading, setLoading] = useState<boolean>(true);

  useEffect(() => {
    let active = true;
    const fetchHistory = async () => {
      try {
        setLoading(true);
        const data = await getAuditHistory(documentId);
        if (active) setHistory(data);
      } catch {
        if (active) setHistory([]);
      } finally {
        if (active) setLoading(false);
      }
    };

    fetchHistory();
    return () => {
      active = false;
    };
  }, [documentId, localEdits]);

  const hasEntries = history.length > 0 || localEdits.length > 0;

  return (
    <div className="sec">
      <h3>Correction history</h3>
      <div className="hist muted">
        {!hasEntries && !loading && "No corrections yet."}
        {loading && !hasEntries && "Loading history..."}

        {/* Persisted logs from backend */}
        {history.map((log) => (
          <div key={log.log_id} style={{ display: "flex", gap: "6px", alignItems: "baseline" }}>
            <span>{log.field_modified}:</span>
            {log.old_value && <s>{log.old_value}</s>}
            <span>→</span>
            <b style={{ color: "var(--ink)" }}>{log.new_value}</b>
            <span style={{ fontSize: "11px", opacity: 0.7, marginLeft: "auto" }}>
              {new Date(log.modified_at).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}
            </span>
          </div>
        ))}

        {/* Local uncommitted session edits if not yet saved */}
        {localEdits.map((e, idx) => (
          <div key={`local-${idx}`} style={{ display: "flex", gap: "6px", alignItems: "baseline" }}>
            <span>{e.field}:</span>
            <s>{e.oldVal}</s>
            <span>→</span>
            <b style={{ color: "var(--accent)" }}>{e.newVal}</b>
            <span style={{ fontSize: "11px", opacity: 0.7, marginLeft: "auto" }}>(current edit)</span>
          </div>
        ))}
      </div>
    </div>
  );
}
