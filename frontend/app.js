document.addEventListener('DOMContentLoaded', () => {
    // UI Elements
    const btnWebcam = document.getElementById('btn-webcam');
    const btnUpload = document.getElementById('btn-upload');
    const uploadControls = document.getElementById('upload-controls');
    const webcamControls = document.getElementById('webcam-controls');
    const fileDropArea = document.getElementById('file-drop-area');
    const videoUpload = document.getElementById('video-upload');
    const startUploadBtn = document.getElementById('start-upload-btn');
    const startWebcamBtn = document.getElementById('start-webcam-btn');
    
    const loadingOverlay = document.getElementById('loading-overlay');
    const webcamVideo = document.getElementById('webcam-video'); 
    const processedFeed = document.getElementById('processed-feed'); 
    const resultVideo = document.getElementById('result-video'); 

    // Live Metrics
    const statusBadge = document.getElementById('status-badge');
    const actionInsight = document.getElementById('action-insight');
    const statTotal = document.getElementById('stat-total');
    const statAttentive = document.getElementById('stat-attentive');
    const statDistracted = document.getElementById('stat-distracted');

    // Analytics Metrics
    const avgScoreEl = document.getElementById('avg-score');
    const peakScoreEl = document.getElementById('peak-score');
    const peakTimeEl = document.getElementById('peak-time');
    const lowScoreEl = document.getElementById('low-score');
    const lowTimeEl = document.getElementById('low-time');
    const keyInsightsList = document.getElementById('key-insights-list');
    const downloadCsvBtn = document.getElementById('download-csv-btn');
    const downloadPdfBtn = document.getElementById('download-pdf-btn');

    // Lesson Plan
    const addPhaseBtn = document.getElementById('add-phase-btn');
    const phaseNameInput = document.getElementById('lesson-phase-name');
    let lessonPhases = [];

    // Tabs
    const tabBtns = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');

    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            // Only toggle if it's a structural tab, not an action button like CSV download
            if(btn.id === 'download-csv-btn' || btn.id === 'add-phase-btn') return;
            tabBtns.forEach(b => b.classList.remove('active'));
            tabContents.forEach(c => c.classList.remove('active-tab'));
            btn.classList.add('active');
            const target = document.getElementById(btn.dataset.target);
            if(target) target.classList.add('active-tab');
        });
    });

    // Sliders
    const sliders = ['pitch-thresh', 'yaw-thresh', 'pitch-offset', 'conf-thresh'];
    const getSettings = () => ({
        pitch_thresh: parseInt(document.getElementById('pitch-thresh').value),
        yaw_thresh: parseInt(document.getElementById('yaw-thresh').value),
        pitch_offset: parseInt(document.getElementById('pitch-offset').value),
        yaw_offset: 0, 
        confidence: parseFloat(document.getElementById('conf-thresh').value),
        grace_period: 5
    });

    sliders.forEach(id => {
        const el = document.getElementById(id);
        const valEl = document.getElementById(id.replace('thresh', 'val').replace('offset', 'off-val'));
        if(el && valEl) {
            el.addEventListener('input', (e) => {
                valEl.innerText = e.target.value;
                if(isWebcamRunning && ws && ws.readyState === WebSocket.OPEN) {
                    ws.send(JSON.stringify({ type: 'settings', settings: getSettings() }));
                }
            });
        }
    });

    // Custom Chart Plugin for Lesson Phases
    const verticalLinePlugin = {
        id: 'verticalLines',
        afterDraw: (chart) => {
            if (lessonPhases.length === 0) return;
            const ctx = chart.ctx;
            const xAxis = chart.scales.x;
            const yAxis = chart.scales.y;
            
            ctx.save();
            ctx.textAlign = 'center';
            ctx.textBaseline = 'bottom';
            ctx.fillStyle = '#f59e0b';
            ctx.strokeStyle = '#f59e0b';
            ctx.lineWidth = 2;
            
            lessonPhases.forEach(phase => {
                // Find label index
                const index = chart.data.labels.indexOf(phase.frame);
                if (index !== -1) {
                    const x = xAxis.getPixelForTick(index);
                    ctx.beginPath();
                    ctx.setLineDash([5, 5]);
                    ctx.moveTo(x, yAxis.top);
                    ctx.lineTo(x, yAxis.bottom);
                    ctx.stroke();
                    ctx.setLineDash([]);
                    
                    // Draw text background
                    const textWidth = ctx.measureText(phase.name).width;
                    ctx.fillStyle = '#1e293b';
                    ctx.fillRect(x - textWidth/2 - 4, yAxis.top - 18, textWidth + 8, 16);
                    
                    ctx.fillStyle = '#f59e0b';
                    ctx.fillText(phase.name, x, yAxis.top - 4);
                }
            });
            ctx.restore();
        }
    };

    // Chart.js Setup
    const ctx = document.getElementById('attentionChart').getContext('2d');
    const chart = new Chart(ctx, {
        type: 'line',
        plugins: [verticalLinePlugin],
        data: { labels: [], datasets: [{ label: 'Attention Score (%)', data: [], borderColor: '#3b82f6', backgroundColor: 'rgba(59, 130, 246, 0.1)', borderWidth: 2, fill: true, tension: 0.4 }] },
        options: { responsive: true, maintainAspectRatio: false, scales: { y: { min: 0, max: 100, grid: { color: 'rgba(255,255,255,0.1)' }, ticks: { color: '#94a3b8' } }, x: { display: false } }, plugins: { legend: { labels: { color: '#f8fafc' } } } }
    });

    const dCtx = document.getElementById('doughnutChart').getContext('2d');
    const doughnutChart = new Chart(dCtx, {
        type: 'doughnut',
        data: { labels: ['Attentive', 'Distracted'], datasets: [{ data: [0, 0], backgroundColor: ['#10b981', '#ef4444'], borderWidth: 0 }] },
        options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: 'bottom', labels: { color: '#f8fafc' } } } }
    });

    let liveFrameCounter = 0;

    function updateChart(score, label) {
        if(chart.data.labels.length > 100) {
            chart.data.labels.shift();
            chart.data.datasets[0].data.shift();
        }
        chart.data.labels.push(label);
        chart.data.datasets[0].data.push(score);
        chart.update();
    }

    function resetChart() {
        chart.data.labels = [];
        chart.data.datasets[0].data = [];
        lessonPhases = [];
        chart.update();
    }

    addPhaseBtn.addEventListener('click', () => {
        const name = phaseNameInput.value.trim();
        if(!name) return;
        
        let currentLabel = liveFrameCounter;
        if (!isWebcamRunning && currentHistoryData.length > 0) {
            currentLabel = Math.floor(resultVideo.currentTime * currentVideoFps);
        }
        
        lessonPhases.push({ frame: currentLabel, name: name });
        chart.update();
        phaseNameInput.value = '';
    });

    function updateMetrics(score, total, attentive) {
        statTotal.innerText = total;
        statAttentive.innerText = attentive;
        statDistracted.innerText = total - attentive;
        
        statusBadge.className = 'status-badge'; // reset
        if (total === 0) {
            statusBadge.innerText = "No Students";
            statusBadge.classList.add('status-neutral');
            actionInsight.innerText = "Waiting for students to appear in frame.";
        } else if (score >= 80) {
            statusBadge.innerText = `Highly Engaged (${score.toFixed(0)}%)`;
            statusBadge.classList.add('status-good');
            actionInsight.innerText = "Excellent focus! Keep up the current pace.";
        } else if (score >= 50) {
            statusBadge.innerText = `Losing Focus (${score.toFixed(0)}%)`;
            statusBadge.classList.add('status-warn');
            actionInsight.innerText = "Attention is dipping. Consider a quick interaction or question.";
        } else {
            statusBadge.innerText = `Distracted (${score.toFixed(0)}%)`;
            statusBadge.classList.add('status-bad');
            actionInsight.innerText = "Critical distraction level. Time to switch activities!";
        }
    }

    function renderHeatmap(heatmapDataArray) {
        const zones = {
            '0-0': { att: 0, dist: 0 }, '1-0': { att: 0, dist: 0 }, '2-0': { att: 0, dist: 0 },
            '0-1': { att: 0, dist: 0 }, '1-1': { att: 0, dist: 0 }, '2-1': { att: 0, dist: 0 }
        };
        
        heatmapDataArray.forEach(pt => {
            const col = Math.min(2, Math.floor(pt.x * 3));
            const row = Math.min(1, Math.floor(pt.y * 2));
            const key = `${col}-${row}`;
            if (pt.attentive) zones[key].att++;
            else zones[key].dist++;
        });
        
        for(const key in zones) {
            const zoneEl = document.getElementById(`zone-${key}`);
            if(zoneEl) {
                const total = zones[key].att + zones[key].dist;
                if(total === 0) {
                    zoneEl.style.backgroundColor = 'transparent';
                    zoneEl.innerHTML = '';
                } else {
                    const attRatio = zones[key].att / total;
                    const r = attRatio > 0.5 ? 16 : 239;
                    const g = attRatio > 0.5 ? 185 : 68;
                    const b = attRatio > 0.5 ? 129 : 68;
                    zoneEl.style.backgroundColor = `rgba(${r}, ${g}, ${b}, 0.8)`;
                    zoneEl.style.display = 'flex';
                    zoneEl.style.alignItems = 'center';
                    zoneEl.style.justifyContent = 'center';
                    zoneEl.innerHTML = `<span style="font-size: 0.9rem; color: white; font-weight: bold; text-shadow: 1px 1px 2px black;">${(attRatio*100).toFixed(0)}%</span>`;
                }
            }
        }
    }

    // Toggle Modes
    btnWebcam.addEventListener('click', () => {
        btnWebcam.classList.add('active');
        btnUpload.classList.remove('active');
        webcamControls.classList.remove('hidden');
        uploadControls.classList.add('hidden');
        
        resultVideo.classList.add('hidden');
        resultVideo.pause();
        processedFeed.classList.remove('hidden');
        processedFeed.src = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7";
    });

    btnUpload.addEventListener('click', () => {
        btnUpload.classList.add('active');
        btnWebcam.classList.remove('active');
        uploadControls.classList.remove('hidden');
        webcamControls.classList.add('hidden');
        stopWebcam();
    });

    // --- Webcam Flow ---
    let isWebcamRunning = false;
    let ws = null;
    let webcamStream = null;
    let sendFrameInterval = null;

    async function startWebcam() {
        try {
            webcamStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
            webcamVideo.srcObject = webcamStream;
            
            const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
            const wsUrl = `${protocol}//${window.location.host}/ws/webcam`;
            ws = new WebSocket(wsUrl);

            ws.onopen = () => {
                isWebcamRunning = true;
                liveFrameCounter = 0;
                startWebcamBtn.innerText = "Stop Webcam";
                startWebcamBtn.style.backgroundColor = "var(--danger)";
                ws.send(JSON.stringify({ type: 'settings', settings: getSettings() }));
                
                const canvas = document.createElement('canvas');
                const ctxCanvas = canvas.getContext('2d');
                
                sendFrameInterval = setInterval(() => {
                    if (webcamVideo.readyState === webcamVideo.HAVE_ENOUGH_DATA) {
                        canvas.width = webcamVideo.videoWidth;
                        canvas.height = webcamVideo.videoHeight;
                        ctxCanvas.drawImage(webcamVideo, 0, 0);
                        const dataUrl = canvas.toDataURL('image/jpeg', 0.6);
                        ws.send(JSON.stringify({ type: 'frame', image: dataUrl }));
                    }
                }, 1000 / 15);
            };

            ws.onmessage = (event) => {
                const data = JSON.parse(event.data);
                processedFeed.src = data.image;
                updateMetrics(data.score, data.total, data.attentive);
                updateChart(data.score, liveFrameCounter++);
            };

            ws.onerror = (e) => {
                console.error("WebSocket Error", e);
                stopWebcam();
                alert("Failed to connect to backend for webcam processing.");
            };

            ws.onclose = () => { stopWebcam(); };

        } catch (e) {
            console.error(e);
            alert("Could not access webcam.");
        }
    }

    function stopWebcam() {
        isWebcamRunning = false;
        if(sendFrameInterval) clearInterval(sendFrameInterval);
        if(ws) ws.close();
        if(webcamStream) webcamStream.getTracks().forEach(t => t.stop());
        startWebcamBtn.innerText = "Start Webcam";
        startWebcamBtn.style.backgroundColor = "var(--primary-color)";
        processedFeed.src = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7";
    }

    startWebcamBtn.addEventListener('click', () => {
        if(isWebcamRunning) stopWebcam();
        else startWebcam();
    });

    // --- Upload Flow ---
    let selectedFile = null;
    let currentHistoryData = [];
    let currentVideoFps = 30;

    // Sync UI with uploaded video playback
    resultVideo.addEventListener('timeupdate', () => {
        if (!currentHistoryData || currentHistoryData.length === 0) return;
        
        const currentFrame = Math.floor(resultVideo.currentTime * currentVideoFps);
        
        let frameData = currentHistoryData[currentHistoryData.length - 1];
        for(let i=0; i<currentHistoryData.length; i++) {
            if(currentHistoryData[i].frame >= currentFrame) {
                frameData = currentHistoryData[i];
                break;
            }
        }
        
        updateMetrics(frameData.score, frameData.total, frameData.attentive);
    });

    videoUpload.addEventListener('change', (e) => {
        selectedFile = e.target.files[0];
        if(selectedFile) {
            fileDropArea.querySelector('.file-msg').innerText = selectedFile.name;
            startUploadBtn.classList.remove('hidden');
        }
    });

    startUploadBtn.addEventListener('click', async () => {
        if(!selectedFile) return;
        
        loadingOverlay.classList.remove('hidden');
        processedFeed.classList.add('hidden');
        resultVideo.classList.add('hidden');
        resetChart();
        document.getElementById('analytics-summary').style.display = 'none';
        document.getElementById('analytics-charts').style.display = 'none';
        downloadCsvBtn.classList.add('hidden');
        downloadPdfBtn.classList.add('hidden');

        const formData = new FormData();
        formData.append('file', selectedFile);
        
        const settings = getSettings();
        for(const [k, v] of Object.entries(settings)) {
            formData.append(k, v);
        }

        try {
            const res = await fetch('/api/upload-video', {
                method: 'POST',
                body: formData
            });
            const data = await res.json();
            
            if(data.error) throw new Error(data.error);

            currentHistoryData = data.history;
            currentVideoFps = data.fps || 30;

            // Populate Main Chart
            chart.data.labels = data.history.map(h => h.frame);
            chart.data.datasets[0].data = data.history.map(h => h.score);
            chart.update();

            // Setup Video
            resultVideo.src = data.video_url;
            resultVideo.classList.remove('hidden');
            resultVideo.play();
            
            // Set initial metrics
            if(currentHistoryData.length > 0) {
                updateMetrics(currentHistoryData[0].score, currentHistoryData[0].total, currentHistoryData[0].attentive);
            }

            // Populate Analytics Dashboard
            if (data.history.length > 0) {
                const totalScore = data.history.reduce((a, b) => a + b.score, 0);
                const avg = totalScore / data.history.length;
                
                let peak = data.history[0];
                let low = data.history[0];
                let totalAtt = 0;
                let totalDist = 0;
                let allHeatmaps = [];
                let totalPhonesEver = 0;
                let totalQuestionsEver = 0;

                data.history.forEach(h => {
                    if (h.score > peak.score) peak = h;
                    if (h.score < low.score) low = h;
                    totalAtt += h.attentive;
                    totalDist += (h.total - h.attentive);
                    if(h.heatmap) allHeatmaps.push(...h.heatmap);
                    if(h.phones) totalPhonesEver += h.phones;
                    if(h.questions) totalQuestionsEver += h.questions;
                });

                avgScoreEl.innerText = `${avg.toFixed(1)}%`;
                peakScoreEl.innerText = `${peak.score.toFixed(1)}%`;
                peakTimeEl.innerText = `at frame ${peak.frame}`;
                lowScoreEl.innerText = `${low.score.toFixed(1)}%`;
                lowTimeEl.innerText = `at frame ${low.frame}`;

                doughnutChart.data.datasets[0].data = [totalAtt, totalDist];
                doughnutChart.update();

                renderHeatmap(allHeatmaps);

                // Insights List
                keyInsightsList.innerHTML = '';
                const insights = [];
                if (avg > 80) insights.push('✅ The classroom was highly engaged overall.');
                else if (avg < 50) insights.push('⚠️ Overall engagement was poor. Review the lesson plan.');
                
                insights.push(`💡 Peak attention occurred near frame ${peak.frame}. Analyze what you were teaching then.`);
                insights.push(`📉 The biggest drop was around frame ${low.frame}. Consider why students lost focus here.`);
                
                if (totalDist > totalAtt) {
                    insights.push('🔴 There was more total distracted time than attentive time.');
                }
                
                if (totalPhonesEver > 5) {
                    insights.push('📱 WARNING: Smartphones were actively detected during the lesson.');
                }
                
                if (totalQuestionsEver > 5) {
                    insights.push('✋ High Interaction: Students were detected raising their hands frequently.');
                }

                insights.forEach(txt => {
                    const li = document.createElement('li');
                    li.innerText = txt;
                    keyInsightsList.appendChild(li);
                });

                // Audio Fusion UI
                const transcriptPanel = document.getElementById('transcript-insights');
                if (data.transcript && data.transcript.length > 0) {
                    const peakTimeSeconds = peak.frame / currentVideoFps;
                    const lowTimeSeconds = low.frame / currentVideoFps;
                    
                    let peakPhrase = "Silence / Not Speaking";
                    let lowPhrase = "Silence / Not Speaking";
                    
                    data.transcript.forEach(seg => {
                        if (peakTimeSeconds >= seg.start && peakTimeSeconds <= seg.end + 2) peakPhrase = seg.text;
                        if (lowTimeSeconds >= seg.start && lowTimeSeconds <= seg.end + 2) lowPhrase = seg.text;
                    });
                    
                    transcriptPanel.innerHTML = `
                        <div style="background: rgba(16, 185, 129, 0.1); border-left: 3px solid #10b981; padding: 10px; margin-bottom: 10px; border-radius: 4px;">
                            <strong>📈 Peak Attention (${peak.score.toFixed(0)}%)</strong><br>
                            <span style="font-size: 0.85rem; color: #94a3b8;">You said:</span> <br>
                            <span style="font-style: italic;">"${peakPhrase}"</span>
                        </div>
                        <div style="background: rgba(239, 68, 68, 0.1); border-left: 3px solid #ef4444; padding: 10px; border-radius: 4px;">
                            <strong>📉 Lowest Attention (${low.score.toFixed(0)}%)</strong><br>
                            <span style="font-size: 0.85rem; color: #94a3b8;">You said:</span> <br>
                            <span style="font-style: italic;">"${lowPhrase}"</span>
                        </div>
                        <p style="font-size: 0.75rem; color: var(--text-secondary); margin-top: 10px;">Generated by OpenAI Whisper Fusion</p>
                    `;
                }

                document.getElementById('analytics-summary').style.display = 'grid';
                document.getElementById('analytics-charts').style.display = 'grid';
                downloadCsvBtn.classList.remove('hidden');
                downloadPdfBtn.classList.remove('hidden');
            }

        } catch (e) {
            console.error(e);
            alert("Error processing video: " + e.message);
            processedFeed.classList.remove('hidden');
        } finally {
            loadingOverlay.classList.add('hidden');
        }
    });

    // CSV Download
    downloadCsvBtn.addEventListener('click', () => {
        if (!currentHistoryData || currentHistoryData.length === 0) return;
        
        const headers = ["Frame", "Score", "Total", "Attentive", "Distracted"];
        const rows = currentHistoryData.map(h => [
            h.frame, h.score.toFixed(2), h.total, h.attentive, h.total - h.attentive
        ]);
        
        let csvContent = "data:text/csv;charset=utf-8," 
            + headers.join(",") + "\n" 
            + rows.map(e => e.join(",")).join("\n");
            
        const encodedUri = encodeURI(csvContent);
        const link = document.createElement("a");
        link.setAttribute("href", encodedUri);
        link.setAttribute("download", "classroom_attention_report.csv");
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
    });

    // PDF Download
    downloadPdfBtn.addEventListener('click', () => {
        const element = document.getElementById('analytics-view');
        // Temporarily style for PDF
        const originalBg = element.style.background;
        element.style.background = '#0f172a';
        element.style.padding = '20px';
        
        html2pdf()
            .set({
                margin: 10,
                filename: 'Classroom_Analytics_Report.pdf',
                image: { type: 'jpeg', quality: 0.98 },
                html2canvas: { scale: 2, useCORS: true, logging: false },
                jsPDF: { unit: 'mm', format: 'a4', orientation: 'landscape' }
            })
            .from(element)
            .save()
            .then(() => {
                element.style.background = originalBg;
                element.style.padding = '';
            });
    });
});
