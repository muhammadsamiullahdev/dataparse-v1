"use client";

import React, { useState, useEffect, useCallback } from "react";
import { Sidebar } from "../components/layout/Sidebar";
import { DashboardView } from "../components/views/DashboardView";
import { AuditView } from "../components/views/AuditView";
import { getDocuments } from "../lib/api";
import { DocumentStatus } from "../lib/types";

export default function Home() {
  const [currentView, setCurrentView] = useState<"dash" | "audit">("dash");
  const [activeDocId, setActiveDocId] = useState<string | null>(null);
  const [auditQueueCount, setAuditQueueCount] = useState<number>(0);
  const [toastMessage, setToastMessage] = useState<string>("");
  const [showToast, setShowToast] = useState<boolean>(false);

  const triggerToast = useCallback((msg: string) => {
    setToastMessage(msg);
    setShowToast(true);
    const timer = setTimeout(() => {
      setShowToast(false);
    }, 2600);
    return () => clearTimeout(timer);
  }, []);

  // Update audit queue count periodically
  const fetchAuditCount = useCallback(async () => {
    try {
      const data = await getDocuments("REQUIRES_AUDIT");
      setAuditQueueCount(data.total || data.documents.length);
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    fetchAuditCount();
    const interval = setInterval(fetchAuditCount, 10000);
    return () => clearInterval(interval);
  }, [fetchAuditCount]);

  const handleNavigate = async (view: "dash" | "audit") => {
    if (view === "audit") {
      if (!activeDocId) {
        // Find first document requiring audit
        try {
          const res = await getDocuments("REQUIRES_AUDIT");
          if (res.documents && res.documents.length > 0) {
            setActiveDocId(res.documents[0].document_id);
            setCurrentView("audit");
          } else {
            // Check any document available
            const allRes = await getDocuments();
            if (allRes.documents && allRes.documents.length > 0) {
              setActiveDocId(allRes.documents[0].document_id);
              setCurrentView("audit");
            } else {
              triggerToast("No documents in the audit queue. Upload a document to start.");
              setCurrentView("dash");
            }
          }
        } catch {
          setCurrentView("dash");
        }
      } else {
        setCurrentView("audit");
      }
    } else {
      setActiveDocId(null);
      setCurrentView("dash");
    }
  };

  const handleOpenDocument = (docId: string) => {
    setActiveDocId(docId);
    setCurrentView("audit");
  };

  const handleBackToDash = () => {
    setActiveDocId(null);
    setCurrentView("dash");
    fetchAuditCount();
  };

  const handleStatusUpdated = (docId: string, newStatus: DocumentStatus) => {
    fetchAuditCount();
  };

  return (
    <div className="app">
      <Sidebar
        currentView={currentView}
        onNavigate={handleNavigate}
        auditQueueCount={auditQueueCount}
      />

      <main>
        {currentView === "dash" && (
          <DashboardView
            onOpenDocument={handleOpenDocument}
            onShowToast={triggerToast}
            onAuditCountUpdate={setAuditQueueCount}
          />
        )}

        {currentView === "audit" && activeDocId && (
          <AuditView
            documentId={activeDocId}
            onBack={handleBackToDash}
            onShowToast={triggerToast}
            onStatusUpdated={handleStatusUpdated}
          />
        )}
      </main>

      {/* Floating Neumorphic Toast */}
      <div id="toast" className={`raise ${showToast ? "show" : ""}`} role="status">
        {toastMessage}
      </div>
    </div>
  );
}
