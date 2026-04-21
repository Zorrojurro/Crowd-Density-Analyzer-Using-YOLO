/* ═══════════════════════════════════════════════
   CrowdSense — Frontend Logic
   Handles: file upload, webcam streaming, results
   ═══════════════════════════════════════════════ */

(() => {
    "use strict";

    // ── DOM refs ──
    const dropZone       = document.getElementById("drop-zone");
    const fileInput      = document.getElementById("file-input");
    const confSlider     = document.getElementById("conf-slider");
    const confValue      = document.getElementById("conf-value");
    const heatmapToggle  = document.getElementById("heatmap-toggle");

    const inputSection      = document.getElementById("input-section");
    const processingSection = document.getElementById("processing-section");
    const processingStatus  = document.getElementById("processing-status");
    const resultsSection    = document.getElementById("results-section");
    const videoResultsSection = document.getElementById("video-results-section");

    // Mode tabs
    const tabUpload  = document.getElementById("tab-upload");
    const tabWebcam  = document.getElementById("tab-webcam");
    const uploadMode = document.getElementById("upload-mode");
    const webcamMode = document.getElementById("webcam-mode");

    // Webcam
    const webcamVideo     = document.getElementById("webcam-video");
    const webcamHud       = document.getElementById("webcam-hud");
    const hudCount        = document.getElementById("hud-count");
    const hudDensity      = document.getElementById("hud-density");
    const hudStatus       = document.getElementById("hud-status");
    const btnStartWebcam  = document.getElementById("btn-start-webcam");
    const btnStopWebcam   = document.getElementById("btn-stop-webcam");
    const webcamStatusText = document.getElementById("webcam-status-text");
    const webcamResultWrap = document.getElementById("webcam-result-wrap");
    const webcamResultImg  = document.getElementById("webcam-result-img");

    const newAnalysisBtn = document.getElementById("new-analysis-btn");
    const newVideoBtn    = document.getElementById("new-video-btn");

    // Image results
    const originalImg    = document.getElementById("original-img");
    const annotatedImg   = document.getElementById("annotated-img");
    const annotatedLabel = document.getElementById("annotated-label");
    const resultCount    = document.getElementById("result-count");
    const resultDensity  = document.getElementById("result-density");
    const resultStatus   = document.getElementById("result-status");
    const resultDims     = document.getElementById("result-dims");
    const statStatus     = document.getElementById("stat-status");
    const detectionsTbody = document.getElementById("detections-tbody");
    const heatmapViewCtrl = document.getElementById("heatmap-view-controls");
    const btnViewDetected = document.getElementById("btn-view-detected");
    const btnViewHeatmap  = document.getElementById("btn-view-heatmap");

    // Video results
    const videoMaxCount  = document.getElementById("video-max-count");
    const videoAvgCount  = document.getElementById("video-avg-count");
    const videoDensity   = document.getElementById("video-density");
    const videoFrames    = document.getElementById("video-frames");
    const resultVideo    = document.getElementById("result-video");
    const chartCanvas    = document.getElementById("density-chart");

    // State
    let annotatedB64 = null;
    let heatmapB64   = null;
    let webcamStream = null;
    let webcamRunning = false;
    let webcamLoopId  = null;
    let isProcessingFrame = false;

    // ── Confidence slider ──
    confSlider.addEventListener("input", () => {
        confValue.textContent = parseFloat(confSlider.value).toFixed(2);
    });

    // ══════════════════════════════════════════════
    //  MODE TABS
    // ══════════════════════════════════════════════

    tabUpload.addEventListener("click", () => switchMode("upload"));
    tabWebcam.addEventListener("click", () => switchMode("webcam"));

    function switchMode(mode) {
        if (mode === "upload") {
            tabUpload.classList.add("active");
            tabWebcam.classList.remove("active");
            uploadMode.classList.remove("hidden");
            webcamMode.classList.add("hidden");
            stopWebcam();
        } else {
            tabWebcam.classList.add("active");
            tabUpload.classList.remove("active");
            webcamMode.classList.remove("hidden");
            uploadMode.classList.add("hidden");
            initWebcam();
        }
    }

    // ══════════════════════════════════════════════
    //  FILE UPLOAD
    // ══════════════════════════════════════════════

    dropZone.addEventListener("click", () => fileInput.click());
    dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("drag-over"); });
    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
    dropZone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropZone.classList.remove("drag-over");
        if (e.dataTransfer.files.length > 0) handleFile(e.dataTransfer.files[0]);
    });
    fileInput.addEventListener("change", () => {
        if (fileInput.files.length > 0) handleFile(fileInput.files[0]);
    });

    newAnalysisBtn.addEventListener("click", resetToUpload);
    newVideoBtn.addEventListener("click", resetToUpload);

    function handleFile(file) {
        const isImage = file.type.startsWith("image/");
        const isVideo = file.type.startsWith("video/");
        if (!isImage && !isVideo) { alert("Please upload an image or video file."); return; }

        showProcessing(isVideo);
        const formData = new FormData();
        formData.append("file", file);
        formData.append("conf", confSlider.value);
        formData.append("heatmap", heatmapToggle.checked ? "true" : "false");

        if (isImage) {
            processImage(formData);
        } else {
            formData.append("frame_skip", "3");
            processVideo(formData);
        }
    }

    function showProcessing(isVideo) {
        inputSection.classList.add("hidden");
        resultsSection.classList.add("hidden");
        videoResultsSection.classList.add("hidden");
        processingSection.classList.remove("hidden");
        processingStatus.textContent = isVideo
            ? "Processing video frames with YOLOv8… This may take a moment."
            : "Running YOLOv8 person detection";
    }

    function resetToUpload() {
        inputSection.classList.remove("hidden");
        resultsSection.classList.add("hidden");
        videoResultsSection.classList.add("hidden");
        processingSection.classList.add("hidden");
        fileInput.value = "";
        annotatedB64 = null;
        heatmapB64   = null;
    }

    // ── Process Image ──
    async function processImage(formData) {
        try {
            const res = await fetch("/api/process-image", { method: "POST", body: formData });
            if (!res.ok) { const err = await res.json(); throw new Error(err.error || "Server error"); }
            displayImageResults(await res.json());
        } catch (err) {
            alert("Error: " + err.message);
            resetToUpload();
        }
    }

    function displayImageResults(data) {
        processingSection.classList.add("hidden");
        resultsSection.classList.remove("hidden");

        animateNumber(resultCount, data.count);
        animateNumber(resultDensity, data.density, true);
        resultStatus.textContent = data.status;
        resultDims.textContent = `${data.dimensions.width} × ${data.dimensions.height}`;

        statStatus.className = "stat-card";
        statStatus.classList.add(`status-${data.status.toLowerCase()}`);

        originalImg.src  = `data:image/jpeg;base64,${data.original_image}`;
        annotatedImg.src = `data:image/jpeg;base64,${data.annotated_image}`;
        annotatedB64 = data.annotated_image;
        heatmapB64   = data.heatmap_image;

        if (heatmapB64) {
            heatmapViewCtrl.classList.remove("hidden");
            btnViewDetected.classList.add("active");
            btnViewHeatmap.classList.remove("active");
        } else {
            heatmapViewCtrl.classList.add("hidden");
        }

        detectionsTbody.innerHTML = "";
        data.detections.forEach((det, i) => {
            const [x1, y1, x2, y2] = det.bbox;
            const w = x2 - x1, h = y2 - y1;
            const cls = det.confidence >= 0.7 ? "conf-high" : det.confidence >= 0.5 ? "conf-mid" : "conf-low";
            const row = document.createElement("tr");
            row.innerHTML = `<td>${i+1}</td><td><span class="conf-badge ${cls}">${(det.confidence*100).toFixed(0)}%</span></td><td>${x1}, ${y1}</td><td>${w} × ${h}</td>`;
            detectionsTbody.appendChild(row);
        });

        resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
    }

    // Heatmap view toggle
    btnViewDetected.addEventListener("click", () => {
        btnViewDetected.classList.add("active"); btnViewHeatmap.classList.remove("active");
        annotatedImg.src = `data:image/jpeg;base64,${annotatedB64}`;
        annotatedLabel.textContent = "Detected";
    });
    btnViewHeatmap.addEventListener("click", () => {
        if (!heatmapB64) return;
        btnViewHeatmap.classList.add("active"); btnViewDetected.classList.remove("active");
        annotatedImg.src = `data:image/jpeg;base64,${heatmapB64}`;
        annotatedLabel.textContent = "Heatmap";
    });

    // ── Process Video ──
    async function processVideo(formData) {
        try {
            const res = await fetch("/api/process-video", { method: "POST", body: formData });
            if (!res.ok) { const err = await res.json(); throw new Error(err.error || "Server error"); }
            displayVideoResults(await res.json());
        } catch (err) {
            alert("Error: " + err.message);
            resetToUpload();
        }
    }

    function displayVideoResults(data) {
        processingSection.classList.add("hidden");
        videoResultsSection.classList.remove("hidden");

        animateNumber(videoMaxCount, data.max_count);
        animateNumber(videoAvgCount, data.avg_count, true);
        animateNumber(videoDensity, data.avg_density, true);
        videoFrames.textContent = data.processed_frames;
        resultVideo.src = `/api/video/${data.video_id}`;
        drawChart(data.frame_counts);
        videoResultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
    }

    // ══════════════════════════════════════════════
    //  LIVE WEBCAM
    // ══════════════════════════════════════════════

    async function initWebcam() {
        try {
            if (webcamStream) return; // already open
            webcamStatusText.textContent = "Requesting camera access…";
            const stream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
                audio: false,
            });
            webcamStream = stream;
            webcamVideo.srcObject = stream;
            webcamStatusText.textContent = 'Camera ready. Click "Start Detection" to begin.';
        } catch (err) {
            webcamStatusText.textContent = "❌ Camera access denied. Please allow camera permissions.";
            console.error("Webcam error:", err);
        }
    }

    btnStartWebcam.addEventListener("click", () => {
        if (!webcamStream) {
            initWebcam().then(() => { if (webcamStream) startDetectionLoop(); });
        } else {
            startDetectionLoop();
        }
    });

    btnStopWebcam.addEventListener("click", stopDetectionLoop);

    function startDetectionLoop() {
        webcamRunning = true;
        btnStartWebcam.classList.add("hidden");
        btnStopWebcam.classList.remove("hidden");
        webcamHud.classList.remove("hidden");
        webcamResultWrap.classList.remove("hidden");
        webcamStatusText.innerHTML = '<span class="live-dot"></span> Live detection running';
        detectLoop();
    }

    function stopDetectionLoop() {
        webcamRunning = false;
        if (webcamLoopId) { clearTimeout(webcamLoopId); webcamLoopId = null; }
        btnStopWebcam.classList.add("hidden");
        btnStartWebcam.classList.remove("hidden");
        webcamStatusText.textContent = 'Detection paused. Click "Start Detection" to resume.';
    }

    function stopWebcam() {
        stopDetectionLoop();
        if (webcamStream) {
            webcamStream.getTracks().forEach(t => t.stop());
            webcamStream = null;
        }
        webcamVideo.srcObject = null;
        webcamHud.classList.add("hidden");
        webcamResultWrap.classList.add("hidden");
    }

    async function detectLoop() {
        if (!webcamRunning) return;

        if (isProcessingFrame) {
            webcamLoopId = setTimeout(detectLoop, 100);
            return;
        }

        isProcessingFrame = true;

        try {
            const frameB64 = captureFrame();
            if (!frameB64) { isProcessingFrame = false; webcamLoopId = setTimeout(detectLoop, 500); return; }

            const res = await fetch("/api/process-frame", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    frame: frameB64,
                    conf: parseFloat(confSlider.value),
                    heatmap: heatmapToggle.checked,
                }),
            });

            if (res.ok) {
                const data = await res.json();
                // Update HUD
                hudCount.textContent   = data.count;
                hudDensity.textContent = data.density;
                hudStatus.textContent  = data.status;

                // Colour the status
                const col = data.status === "HIGH" ? "#f87171" : data.status === "MEDIUM" ? "#fbbf24" : "#34d399";
                hudStatus.style.color = col;

                // Show annotated frame
                webcamResultImg.src = `data:image/jpeg;base64,${data.annotated_frame}`;
            }
        } catch (err) {
            console.error("Frame processing error:", err);
        }

        isProcessingFrame = false;

        if (webcamRunning) {
            // ~2-3 FPS for smooth experience without overloading
            webcamLoopId = setTimeout(detectLoop, 350);
        }
    }

    function captureFrame() {
        if (!webcamVideo.videoWidth) return null;
        const canvas = document.createElement("canvas");
        canvas.width  = webcamVideo.videoWidth;
        canvas.height = webcamVideo.videoHeight;
        const ctx = canvas.getContext("2d");
        ctx.drawImage(webcamVideo, 0, 0);
        return canvas.toDataURL("image/jpeg", 0.7);
    }

    // ══════════════════════════════════════════════
    //  CHART (canvas, no lib)
    // ══════════════════════════════════════════════

    function drawChart(counts) {
        const ctx = chartCanvas.getContext("2d");
        const dpr = window.devicePixelRatio || 1;
        const rect = chartCanvas.parentElement.getBoundingClientRect();
        const W = rect.width - 48, H = 240;
        chartCanvas.width = W * dpr; chartCanvas.height = H * dpr;
        chartCanvas.style.width = W + "px"; chartCanvas.style.height = H + "px";
        ctx.scale(dpr, dpr);

        const pad = { top: 20, right: 20, bottom: 36, left: 50 };
        const plotW = W - pad.left - pad.right, plotH = H - pad.top - pad.bottom;
        const maxVal = Math.max(...counts, 1), n = counts.length;

        ctx.strokeStyle = "rgba(255,255,255,0.06)"; ctx.lineWidth = 1;
        for (let i = 0; i <= 5; i++) {
            const y = pad.top + (plotH / 5) * i;
            ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(pad.left + plotW, y); ctx.stroke();
            ctx.fillStyle = "#64748b"; ctx.font = "11px Inter,sans-serif"; ctx.textAlign = "right";
            ctx.fillText(Math.round(maxVal - (maxVal / 5) * i), pad.left - 10, y + 4);
        }
        ctx.fillStyle = "#64748b"; ctx.font = "11px Inter,sans-serif"; ctx.textAlign = "center";
        ctx.fillText("Frame Index", pad.left + plotW / 2, H - 4);

        if (n < 2) return;

        const gradient = ctx.createLinearGradient(0, pad.top, 0, pad.top + plotH);
        gradient.addColorStop(0, "rgba(99,102,241,0.35)"); gradient.addColorStop(1, "rgba(99,102,241,0.02)");

        ctx.beginPath();
        for (let i = 0; i < n; i++) {
            const x = pad.left + (i / (n - 1)) * plotW;
            const y = pad.top + plotH - (counts[i] / maxVal) * plotH;
            i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
        }
        ctx.lineTo(pad.left + plotW, pad.top + plotH);
        ctx.lineTo(pad.left, pad.top + plotH);
        ctx.closePath(); ctx.fillStyle = gradient; ctx.fill();

        ctx.beginPath();
        for (let i = 0; i < n; i++) {
            const x = pad.left + (i / (n - 1)) * plotW;
            const y = pad.top + plotH - (counts[i] / maxVal) * plotH;
            i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
        }
        ctx.strokeStyle = "#6366f1"; ctx.lineWidth = 2.5; ctx.lineJoin = "round"; ctx.stroke();
    }

    // ── Number animation ──
    function animateNumber(el, target, isFloat = false) {
        const duration = 600, start = performance.now();
        function tick(now) {
            const p = Math.min((now - start) / duration, 1);
            const e = 1 - Math.pow(1 - p, 3);
            el.textContent = isFloat ? (target * e).toFixed(target < 10 ? 3 : 1) : Math.round(target * e);
            if (p < 1) requestAnimationFrame(tick);
        }
        requestAnimationFrame(tick);
    }

})();
