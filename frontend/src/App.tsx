import { ChangeEvent, DragEvent, FormEvent, useState } from "react";
import { ArrowRight, CheckCircle2, CircleAlert, Download, FileCheck2, FileImage, FileText, History, Info, ScanSearch, ShieldCheck, Trash2, UploadCloud, X } from "lucide-react";

type LesionBbox = { x: number; y: number; w: number; h: number } | null;

type Result = {
  predicted_class: string;
  class_name: string;
  confidence: number;
  probabilities: Record<string, number>;
  original_image: string;
  heatmap: string | null;
  lesion_bbox?: LesionBbox;
};

type HistoryItem = {
  id: string;
  timestamp: string;
  patient_id: string;
  patient_name?: string;
  age: string;
  sex: string;
  localization: string;
  clinical_notes?: string;
  predicted_class: string;
  class_name: string;
  confidence: number;
  probabilities: Record<string, number>;
  original_image?: string;
  heatmap?: string | null;
};

const API = "http://127.0.0.1:8000";
const locations = [
  "Abdomen",
  "Acral",
  "Back",
  "Chest",
  "Ear",
  "Face",
  "Foot",
  "Genital",
  "Hand",
  "Lower extremity",
  "Neck",
  "Scalp",
  "Trunk",
  "Unknown",
  "Upper extremity",
];

const classLabels: Record<string, string> = {
  nv: "Melanocytic nevi",
  mel: "Melanoma",
  bkl: "Benign keratosis",
  bcc: "Basal cell carcinoma",
  akiec: "Actinic keratoses / intraepithelial carcinoma",
  vasc: "Vascular lesions",
  df: "Dermatofibroma",
};

function App() {
  const [page, setPage] = useState<"analysis" | "about" | "history">("analysis");
  const [patientId, setPatientId] = useState("");
  const [patientName, setPatientName] = useState("");
  const [age, setAge] = useState("");
  const [sex, setSex] = useState("Unknown");
  const [localization, setLocalization] = useState("Unknown");
  const [clinicalNotes, setClinicalNotes] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [invalidImage, setInvalidImage] = useState(false);

  const [history, setHistory] = useState<HistoryItem[]>(() => {
    try {
      const saved = localStorage.getItem("dermavision_analysis_history");
      return saved ? JSON.parse(saved) : [];
    } catch {
      return [];
    }
  });

  const [quickActionNotice, setQuickActionNotice] = useState("");
  const [showClearConfirm, setShowClearConfirm] = useState(false);

  const selectFile = (candidate: File | undefined) => {
    if (!candidate) return;
    if (!candidate.type.match(/^image\/(jpeg|png)$/)) {
      setError("Please upload a JPG, JPEG, or PNG image.");
      return;
    }
    if (candidate.size > 10 * 1024 * 1024) {
      setError("Images must be 10 MB or smaller.");
      return;
    }
    setFile(candidate);
    setPreview(URL.createObjectURL(candidate));
    setResult(null);
    setError("");
    setInvalidImage(false);
  };

  const removeFile = () => {
    if (preview) URL.revokeObjectURL(preview);
    setFile(null);
    setPreview(null);
    setResult(null);
    setError("");
    setInvalidImage(false);
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    selectFile(event.dataTransfer.files[0]);
  };

  const handleChange = (event: ChangeEvent<HTMLInputElement>) => selectFile(event.target.files?.[0]);

  const formReady = Boolean(
    patientId.trim() &&
    patientName.trim() &&
    age !== "" &&
    Number(age) >= 0 &&
    Number(age) <= 120 &&
    sex &&
    localization &&
    file
  );

  const makeForm = () => {
    const form = new FormData();
    form.append("image", file!);
    form.append("patient_id", patientId.trim());
    form.append("patient_name", patientName.trim());
    form.append("age", age);
    form.append("sex", sex);
    form.append("localization", localization);
    form.append("clinical_notes", clinicalNotes.trim());
    return form;
  };

  const analyze = async (event: FormEvent) => {
    event.preventDefault();
    if (!formReady) {
      setError("Please complete the required patient information before starting analysis.");
      return;
    }

    setBusy(true);
    setError("");
    setInvalidImage(false);

    try {
      const response = await fetch(`${API}/api/predict`, { method: "POST", body: makeForm() });
      const data = await response.json();

      if (response.status === 422) {
        setInvalidImage(true);
        setResult(null);
        setError("The uploaded image does not appear to be a suitable dermatological image. Please upload a clear skin-lesion image.");
        return;
      }

      if (!response.ok) throw new Error(data.detail || "Analysis could not be completed.");
      setResult(data);

      // Save metadata and images to history
      const formattedDate = new Date().toLocaleDateString("en-GB", {
        day: "2-digit",
        month: "short",
        year: "numeric",
      });

      const historyRecord: HistoryItem = {
        id: `${Date.now()}-${Math.random().toString(36).substring(2, 7)}`,
        timestamp: formattedDate,
        patient_id: patientId.trim(),
        patient_name: patientName.trim(),
        age: age,
        sex: sex,
        localization: localization,
        clinical_notes: clinicalNotes.trim(),
        predicted_class: data.predicted_class,
        class_name: data.class_name,
        confidence: data.confidence,
        probabilities: data.probabilities,
        original_image: data.original_image,
        heatmap: data.heatmap,
      };

      setHistory((prev) => {
        const updated = [historyRecord, ...prev].slice(0, 15);
        try {
          localStorage.setItem("dermavision_analysis_history", JSON.stringify(updated));
        } catch (err) {
          console.warn("Could not save full images to localStorage, trying fallback", err);
          const lightweight = updated.map((rec, idx) => idx === 0 ? rec : { ...rec, original_image: undefined, heatmap: undefined });
          try {
            localStorage.setItem("dermavision_analysis_history", JSON.stringify(lightweight));
          } catch {}
        }
        return updated;
      });

      setTimeout(() => {
        const resultsEl = document.getElementById("results-section");
        if (resultsEl) resultsEl.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 100);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "The analysis service is unavailable.");
    } finally {
      setBusy(false);
    }
  };

  const handleViewResultsClick = () => {
    if (result) {
      const resultsEl = document.getElementById("results-section");
      if (resultsEl) resultsEl.scrollIntoView({ behavior: "smooth", block: "start" });
    } else {
      setQuickActionNotice("No analysis results available yet. Upload an image to begin.");
      setTimeout(() => setQuickActionNotice(""), 4000);
    }
  };

  const handleViewHistoryClick = () => {
    setPage("history");
  };

  const handleSelectHistoryItem = (item: HistoryItem) => {
    setResult({
      predicted_class: item.predicted_class,
      class_name: item.class_name,
      confidence: item.confidence,
      probabilities: item.probabilities,
      original_image: item.original_image || preview || "",
      heatmap: item.heatmap !== undefined ? item.heatmap : null,
    });
    setPatientId(item.patient_id);
    if (item.patient_name) setPatientName(item.patient_name);
    setAge(item.age);
    setSex(item.sex);
    setLocalization(item.localization);
    if (item.clinical_notes) setClinicalNotes(item.clinical_notes);

    setPage("analysis");
    setTimeout(() => {
      const resultsEl = document.getElementById("results-section");
      if (resultsEl) resultsEl.scrollIntoView({ behavior: "smooth", block: "start" });
    }, 100);
  };

  const handleClearHistory = () => {
    setHistory([]);
    try {
      localStorage.removeItem("dermavision_analysis_history");
    } catch {}
    setShowClearConfirm(false);
  };

  const handleDeleteSingleItem = (id: string) => {
    setHistory((prev) => {
      const updated = prev.filter((item) => item.id !== id);
      try {
        localStorage.setItem("dermavision_analysis_history", JSON.stringify(updated));
      } catch (err) {
        console.error("Could not update localStorage", err);
      }
      return updated;
    });
  };

  const downloadReport = async () => {
    if (!formReady || !result) return;

    setBusy(true);
    setError("");

    try {
      const response = await fetch(`${API}/api/report`, { method: "POST", body: makeForm() });
      if (!response.ok) {
        const data = await response.json();
        throw new Error(data.detail || "The report could not be generated.");
      }

      const rawBlob = await response.blob();
      const blob = new Blob([rawBlob], { type: "application/pdf" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.setAttribute("download", "dermatological-analysis-report.pdf");
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "The report could not be generated.");
    } finally {
      setBusy(false);
    }
  };

  const chartData = result
    ? Object.entries(result.probabilities)
        .sort(([, first], [, second]) => second - first)
        .map(([name, probability]) => ({
          name,
          label: classLabels[name] || name,
          probability,
        }))
    : [];

  const confidenceText = result ? `${Number(result.confidence).toFixed(1)}%` : "0.0%";
  const confidenceValue = result ? Math.max(0, Math.min(100, Number(result.confidence))) : 0;
  const imageDataUrl = (value: string) => {
    if (!value) return "";
    if (value.startsWith("data:") || value.startsWith("blob:") || value.startsWith("http")) {
      return value;
    }
    return `data:image/png;base64,${value}`;
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <button className="brand" onClick={() => setPage("analysis")} aria-label="DermaVision AI analysis">
          <span className="brand-mark"><ScanSearch size={19} /></span>
          <span className="brand-copy">
            <strong>DermaVision AI</strong>
            <small>Dermatological Image Analysis</small>
          </span>
        </button>

        <nav>
          <button className={page === "analysis" ? "active" : ""} onClick={() => setPage("analysis")}>Analysis</button>
          <button className={page === "history" ? "active" : ""} onClick={() => setPage("history")}>History</button>
          <button className={page === "about" ? "active" : ""} onClick={() => setPage("about")}>About</button>
        </nav>

        <span className="system-status"><i /> AI System Ready</span>
      </header>

      {page === "about" ? (
        <AboutPage />
      ) : page === "history" ? (
        <main className="history-page">
          <section className="panel history-panel">
            <div className="panel-heading section-head-row">
              <div>
                <h2>History</h2>
                <p>Review your previous image analysis records.</p>
              </div>
              <div className="history-header-actions">
                {history.length > 0 && (
                  <button
                    type="button"
                    className="clear-history-btn"
                    onClick={() => setShowClearConfirm(true)}
                  >
                    <Trash2 size={13} />
                    Clear History
                  </button>
                )}
                <History size={22} />
              </div>
            </div>

            {history.length === 0 ? (
              <div className="history-empty-state">
                <div className="history-empty-icon">
                  <History size={24} />
                </div>
                <h4>No analysis history yet</h4>
                <p>Completed analyses will appear here.</p>
              </div>
            ) : (
              <div className="history-grid">
                {history.map((item) => (
                  <div className="history-card" key={item.id}>
                    <div className="history-card-top">
                      <span className="history-patient-id">{item.patient_id}</span>
                      <span className="history-date">{item.timestamp}</span>
                    </div>

                    <div className="history-card-main">
                      <h3 className="history-condition">{item.class_name}</h3>
                      <span className="history-confidence">
                        {Number(item.confidence).toFixed(1)}%
                      </span>
                    </div>

                    <p className="history-meta">
                      Age: {item.age} • {item.sex} • {item.localization}
                    </p>

                    <div className="history-card-footer">
                      <button
                        type="button"
                        className="delete-single-item-btn"
                        onClick={() => handleDeleteSingleItem(item.id)}
                        title="Delete this record"
                      >
                        <Trash2 size={13} />
                        Delete
                      </button>

                      <button
                        type="button"
                        className="view-result-btn"
                        onClick={() => handleSelectHistoryItem(item)}
                      >
                        View Result <ArrowRight size={13} />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>

          {showClearConfirm && (
            <div className="modal-backdrop" onClick={() => setShowClearConfirm(false)}>
              <div className="confirm-modal" onClick={(e) => e.stopPropagation()}>
                <div className="confirm-modal-header">
                  <Trash2 size={20} color="#dc2626" />
                  <h3>Clear Analysis History</h3>
                </div>
                <p>Clear all analysis history? This action cannot be undone.</p>
                <div className="confirm-modal-actions">
                  <button
                    type="button"
                    className="secondary-button"
                    onClick={() => setShowClearConfirm(false)}
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    className="danger-button"
                    onClick={handleClearHistory}
                  >
                    Clear History
                  </button>
                </div>
              </div>
            </div>
          )}

          <footer className="clinical-disclaimer">
            <p>Research & Educational Use</p>
            <span>This application is intended for research and educational purposes and should not be used as a substitute for professional medical diagnosis.</span>
          </footer>
        </main>
      ) : (
        <main className="analysis-page">
          <section className="hero-banner">
            <div className="hero-banner-main">
              {/* COL 1 — Heading + Subtitle */}
              <div className="hero-heading-col">
                <h1 className="hero-heading">
                  AI-powered dermatological
                  <br />
                  <em>image analysis.</em>
                </h1>
                <p className="hero-subtitle">
                  Enter the required clinical information, then upload an image for
                  AI-assisted dermatological analysis.
                </p>
              </div>

              {/* COL 2 — Hidden (subtitle moved to col 1) */}
              <div className="hero-subtitle-col" />

              {/* COL 3 — Image visual */}
              <div className="hero-visual-col">
                <div className="hero-image-wrap">
                  <img
                    src="/skinlesion.png"
                    alt="Dermatological lesion sample"
                    className="hero-lesion-img"
                  />

                  {/* Top-right badge */}
                  <div className="hero-badge hero-badge-top">
                    <div>
                      <strong>Early detection</strong>
                      <small>Better outcomes</small>
                    </div>
                  </div>

                  {/* Bottom-right badge */}
                  <div className="hero-badge hero-badge-bottom">
                    <ShieldCheck size={12} color="#3ca97d" />
                    <div>
                      <strong>Secure local analysis</strong>
                      <small>Research environment</small>
                    </div>
                  </div>
                </div>
              </div>
            </div>

            {/* HERO QUICK ACTIONS */}
            <div className="hero-quick-actions">
              <div
                className="hero-action-card"
                onClick={handleViewResultsClick}
                role="button"
                tabIndex={0}
              >
                <div className="hero-action-left">
                  <div className="hero-action-icon">
                    <FileText size={18} />
                  </div>
                  <div className="hero-action-text">
                    <h4>Analysis Results</h4>
                    <p>View the latest dermatological image analysis result.</p>
                  </div>
                </div>
                <button type="button" className="hero-action-btn">
                  View Results <ArrowRight size={14} />
                </button>
              </div>

              <div
                className="hero-action-card"
                onClick={handleViewHistoryClick}
                role="button"
                tabIndex={0}
              >
                <div className="hero-action-left">
                  <div className="hero-action-icon">
                    <History size={18} />
                  </div>
                  <div className="hero-action-text">
                    <h4>History</h4>
                    <p>Review previous image analysis records.</p>
                  </div>
                </div>
                <button type="button" className="hero-action-btn">
                  View History <ArrowRight size={14} />
                </button>
              </div>
            </div>

            {quickActionNotice && (
              <div className="quick-action-notice">
                <Info size={16} />
                <span>{quickActionNotice}</span>
              </div>
            )}
          </section>

          <div className="dashboard-grid">
            <section className="panel patient-panel">
              <div className="panel-heading">
                <div>
                  <h2>Patient Information</h2>
                  <p>Enter the clinical information required for image assessment.</p>
                </div>
                <ShieldCheck size={20} />
              </div>

              <div className="patient-fields">
                <label>
                  Patient ID <span>*</span>
                  <input value={patientId} onChange={(event) => setPatientId(event.target.value)} placeholder="PAT-0001" required />
                </label>
                <label>
                  Patient Name <span>*</span>
                  <input value={patientName} onChange={(event) => setPatientName(event.target.value)} placeholder="Enter patient name" required />
                </label>
                <label>
                  Age <span>*</span>
                  <input type="number" min="0" max="120" value={age} onChange={(event) => setAge(event.target.value)} placeholder="Enter age" required />
                </label>
                <label>
                  Sex <span>*</span>
                  <select value={sex} onChange={(event) => setSex(event.target.value)} required>
                    <option value="Female">Female</option>
                    <option value="Male">Male</option>
                    <option value="Unknown">Unknown / Prefer not to specify</option>
                  </select>
                </label>
                <label>
                  Lesion Localization <span>*</span>
                  <select value={localization} onChange={(event) => setLocalization(event.target.value)} required>
                    {locations.map((location) => (
                      <option key={location} value={location}>{location}</option>
                    ))}
                  </select>
                </label>
                <label>
                  Clinical Notes
                  <input type="text" value={clinicalNotes} onChange={(event) => setClinicalNotes(event.target.value)} placeholder="Add any relevant clinical observations or history." />
                </label>
              </div>
            </section>

            <section className="panel upload-panel">
              <div className="panel-heading">
                <div>
                  <h2>Lesion Image</h2>
                  <p>Upload a clear image of the area of concern for analysis.</p>
                </div>
                <FileImage size={20} />
              </div>

              <div className="upload-dropzone" onDrop={handleDrop} onDragOver={(event) => event.preventDefault()}>
                {preview ? (
                  <div className="preview-wrap">
                    <div className="preview-img-side">
                      <img src={preview} alt="Uploaded lesion preview" />
                    </div>
                    <div className="preview-info-side">
                      <span className="preview-label">Uploaded Image</span>
                      <p className="preview-filename">{file?.name}</p>
                      <span className="preview-meta">
                        {file ? (file.size / 1024 < 1000 ? `${(file.size / 1024).toFixed(1)} KB` : `${(file.size / (1024 * 1024)).toFixed(2)} MB`) : ""} &nbsp;·&nbsp; {file?.type?.replace("image/", "").toUpperCase()}
                      </span>
                      <div className="preview-ready-badge">Ready for Analysis</div>
                    </div>
                    <button type="button" className="remove-file" onClick={removeFile} title="Remove image">
                      <X size={13} />
                    </button>
                  </div>
                ) : (
                  <>
                    <div className="upload-icon"><UploadCloud size={30} /></div>
                    <strong>Drop lesion image here</strong>
                    <span>or</span>
                    <label className="browse-link">
                      Browse image
                      <input type="file" accept="image/jpeg,image/png" onChange={handleChange} />
                    </label>
                    <small>JPG, JPEG, PNG · Max 10 MB</small>
                  </>
                )}
              </div>

              <div className="action-row">
                <button className="primary-button" type="button" onClick={analyze} disabled={busy || !formReady}>
                  {busy ? "Analyzing Image..." : "Analyze Image"}
                  <ArrowRight size={16} />
                </button>
              </div>

              {!formReady && !error && (
                <p className="form-hint">Complete the required patient information and upload a lesion image to proceed.</p>
              )}
            </section>
          </div>

          {error && (
            <div className="message-box error-box">
              <CircleAlert size={18} />
              <span>{error}</span>
            </div>
          )}

          {invalidImage && (
            <div className="message-box info-box">
              <Info size={18} />
              <span>The image does not meet the required clinical image quality for dermatologic assessment.</span>
            </div>
          )}

          {result && (
            <section className="results-panel panel" id="results-section">
              <div className="panel-heading section-head-row">
                <div>
                  <h2>Analysis Results</h2>
                  <p>AI-assisted dermatological assessment</p>
                </div>
                <FileCheck2 size={22} />
              </div>

              <div className="result-summary">
                <div className="result-card primary-result">
                  <div className="result-condition">
                    <p className="result-kicker">Identified Condition</p>
                    <h3>{result.class_name}</h3>
                  </div>

                  <div className="confidence-panel">
                    <p className="result-kicker">Confidence</p>
                    <div className="confidence-ring" style={{ background: `conic-gradient(var(--teal) ${confidenceValue}%, #e3edf3 0)` }}>
                      <div className="confidence-ring-inner">
                        <strong>{confidenceText}</strong>
                        <span>Confidence</span>
                      </div>
                    </div>
                  </div>
                </div>

              </div>

              <div className="assessment-grid">
                {/* 1. Original Image */}
                <div className="panel-subcard">
                  <div className="subcard-header">
                    <h3>Original Image</h3>
                  </div>
                  <div className="image-frame">
                    {result.original_image || preview ? (
                      <img src={imageDataUrl(result.original_image || preview || "")} alt="Original lesion" />
                    ) : (
                      <div className="placeholder" style={{ padding: '24px', textAlign: 'center', color: 'rgba(23, 52, 68, 0.6)' }}>
                        Medical image not stored in history record
                      </div>
                    )}
                  </div>
                  <p className="heatmap-caption">Uploaded dermatological skin photo.</p>
                </div>

                {/* 2. Detected Lesion Region */}
                <div className="panel-subcard">
                  <div className="subcard-header">
                    <h3>Detected Lesion Region</h3>
                  </div>
                  <div className="image-frame lesion-frame">
                    {result.original_image || preview ? (
                      <div className="lesion-bbox-container">
                        <div className="lesion-img-wrapper">
                          <img src={imageDataUrl(result.original_image || preview || "")} alt="Detected lesion region" className="lesion-base-img" />
                          {result.lesion_bbox && (
                            <svg
                              className="lesion-bbox-svg"
                              viewBox="0 0 1 1"
                              preserveAspectRatio="none"
                              xmlns="http://www.w3.org/2000/svg"
                            >
                              {/* Dashed red bounding box on original image */}
                              <rect
                                x={result.lesion_bbox.x}
                                y={result.lesion_bbox.y}
                                width={result.lesion_bbox.w}
                                height={result.lesion_bbox.h}
                                fill="none"
                                stroke="#ff2a2a"
                                strokeWidth="0.009"
                                strokeDasharray="0.022 0.014"
                                strokeLinecap="round"
                              />
                            </svg>
                          )}
                          {/* Dashed red bounding box on original image */}
                        </div>
                      </div>
                    ) : (
                      <div className="placeholder">No image available</div>
                    )}
                  </div>
                  <p className="heatmap-caption">Dashed box isolates the detected lesion region on the original skin image.</p>
                </div>

                {/* 3. Attention Heatmap */}
                <div className="panel-subcard">
                  <div className="subcard-header">
                    <h3>Attention Heatmap</h3>
                  </div>
                  <div className="image-frame heatmap-frame">
                    {result.heatmap ? (
                      <div className="heatmap-bbox-container">
                        <div className="heatmap-img-wrapper">
                          <img src={imageDataUrl(result.heatmap)} alt="Heatmap overlay" className="heatmap-base-img" />
                        </div>
                      </div>
                    ) : (
                      <div className="placeholder">No heatmap available</div>
                    )}
                  </div>
                  <p className="heatmap-caption">Model attention distribution heatmap showing region activation intensity.</p>
                </div>
              </div>

              <div className="panel-subcard distribution-card">
                <div className="subcard-header">
                  <h3>Assessment Probabilities</h3>
                </div>

                <div className="probability-list">
                  {chartData.map((entry) => (
                    <div className="probability-item" key={entry.name}>
                      <div className="probability-head">
                        <span>{entry.label}</span>
                        <strong>{Number(entry.probability).toFixed(1)}%</strong>
                      </div>
                      <div className="probability-bar">
                        <span style={{ width: `${Math.max(0, Math.min(100, Number(entry.probability)))}%` }} />
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div style={{ marginTop: '20px', display: 'flex', justifyContent: 'flex-end' }}>
                <button 
                  type="button" 
                  className="secondary-button" 
                  onClick={downloadReport}
                  style={{ 
                    padding: '16px 24px', 
                    fontSize: '15px', 
                    fontWeight: 600,
                    borderRadius: '12px', 
                    background: 'linear-gradient(135deg, #f7fafb 0%, #f1f7f8 100%)',
                    display: 'flex',
                    alignItems: 'center',
                    gap: '10px'
                  }}
                >
                  <Download size={18} />
                  Download Report
                </button>
              </div>
            </section>
          )}

          <footer className="clinical-disclaimer">
            <p>Research & Educational Use</p>
            <span>This application is intended for research and educational purposes and should not be used as a substitute for professional medical diagnosis.</span>
          </footer>
        </main>
      )}

      {/* CLEAR HISTORY CONFIRMATION MODAL */}
      {showClearConfirm && (
        <div className="modal-backdrop" onClick={() => setShowClearConfirm(false)}>
          <div className="confirm-modal" onClick={(e) => e.stopPropagation()}>
            <div className="confirm-modal-header">
              <Trash2 size={20} color="#dc2626" />
              <h3>Clear Analysis History</h3>
            </div>
            <p>Clear all analysis history? This action cannot be undone.</p>
            <div className="confirm-modal-actions">
              <button
                type="button"
                className="secondary-button"
                onClick={() => setShowClearConfirm(false)}
              >
                Cancel
              </button>
              <button
                type="button"
                className="danger-button"
                onClick={handleClearHistory}
              >
                Clear History
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function AboutPage() {
  return (
    <main className="about-page">
      <p className="eyebrow">DermaVision AI</p>
      <h1>
        Clinical skin lesion
        <br />
        <em>review workflow.</em>
      </h1>
      <p className="about-lede">
        This research application supports dermatological image interpretation for structured clinical intake, lesion review, and explanatory assessment support.
      </p>

      <div className="about-grid">
        <section className="info-card">
          <h2>Clinical workflow</h2>
          <p>Patient metadata, lesion localization, and upload-based assessment are combined for structured image review.</p>
        </section>
        <section className="info-card">
          <h2>Assessment support</h2>
          <p>Visual overlays highlight the regions receiving greater attention during the image assessment to support clinician review.</p>
        </section>
        <section className="info-card">
          <h2>Supported classes</h2>
          <div className="class-list">
            {Object.entries(classLabels).map(([key, label]) => (
              <span key={key}><b>{key}</b>{label}</span>
            ))}
          </div>
        </section>
        <section className="info-card">
          <h2>Research context</h2>
          <div className="class-list">
            <span>Dermatology review</span>
            <span>Image analysis</span>
            <span>Clinical workflow</span>
          </div>
        </section>
      </div>
    </main>
  );
}

export default App;
