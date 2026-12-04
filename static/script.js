// script.js
function sendAction(actionType) {
    fetch('/api/action', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({ action: actionType })
    })
    .then(response => response.json())
    .then(data => {
        console.log('Action successful:', actionType);
        // Force immediate refresh
        pollState();
    })
    .catch(error => {
        console.error('Error sending action:', error);
    });
}

function pollState() {
    fetch('/api/state')
        .then(response => response.json())
        .then(data => {
            // Update Recognized Text
            document.getElementById('recognized-text').textContent = data.recognized_text;
            
            // Speaking indicator
            const speakingInd = document.getElementById('speaking-indicator');
            if (data.is_speaking) {
                speakingInd.classList.remove('d-none');
            } else {
                speakingInd.classList.add('d-none');
            }

            // Current Gesture Badge
            const gestureBadge = document.getElementById('gesture-badge');
            const currentGestureSpan = document.getElementById('current-gesture');
            if (data.current_gesture && !data.training_mode) {
                gestureBadge.classList.remove('d-none');
                currentGestureSpan.textContent = data.current_gesture;
            } else {
                gestureBadge.classList.add('d-none');
            }

            // Training mode Logic
            const trainingOverlay = document.getElementById('training-overlay');
            const initialBtns = document.getElementById('train-initial-buttons');
            const activeBtns = document.getElementById('train-active-buttons');

            if (data.training_mode) {
                trainingOverlay.classList.remove('d-none');
                
                document.getElementById('train-letter').textContent = data.current_training_letter;
                document.getElementById('train-samples').textContent = data.samples_collected;
                document.getElementById('train-needed').textContent = data.samples_needed;

                initialBtns.classList.add('d-none');
                activeBtns.classList.remove('d-none');

                // Enable/disable next and save based on current state
                const btnNext = document.getElementById('btn-train-next');
                const btnSave = document.getElementById('btn-train-save');

                if (data.current_training_letter == null || data.current_training_letter === "") {
                    // All collected
                    trainingOverlay.innerHTML = "<strong>Training Finished!</strong> Click Save & Train Model.";
                    btnNext.disabled = true;
                    btnSave.disabled = false;
                } else {
                    if (data.samples_collected >= data.samples_needed) {
                        btnNext.disabled = false;
                        btnSave.disabled = false;
                    } else {
                        btnNext.disabled = true;
                        btnSave.disabled = true;
                    }
                }

            } else {
                trainingOverlay.classList.add('d-none');
                initialBtns.classList.remove('d-none');
                activeBtns.classList.add('d-none');
            }

            // Update System Data pane
            document.getElementById('total-samples-badge').textContent = data.total_saved_samples || 0;
            const loadedBadge = document.getElementById('model-loaded-badge');
            if (data.is_model_loaded) {
                loadedBadge.textContent = "Yes";
                loadedBadge.className = "badge bg-success";
            } else {
                loadedBadge.textContent = "No";
                loadedBadge.className = "badge bg-secondary";
            }
        })
        .catch(error => {
            console.error('Error fetching state:', error);
        });
}

// Poll backend every 200ms
setInterval(pollState, 200);

// ==========================================
// KEYBOARD ACCESSIBILITY
// ==========================================
document.addEventListener('keydown', function(event) {
    if (event.target.tagName === 'INPUT' || event.target.tagName === 'TEXTAREA') return;

    if (event.code === 'Space') {
        event.preventDefault(); 
        sendAction('space');
    } else if (event.code === 'Backspace') {
        event.preventDefault(); 
        sendAction('backspace');
    }
});

// ==========================================
// PICTURE IN PICTURE (PiP) ENGINE
// ==========================================
let pipAnimationFrame = null;

function renderPiPCanvas() {
    const canvas = document.getElementById('pip-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const img = document.getElementById('video_feed');
    const textObj = document.getElementById('recognized-text');
    
    // Check if the MJPEG image is actively loaded
    if (img.complete && img.naturalWidth !== 0) {
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
        
        const displayTxt = textObj.textContent.trim();
        
        if (displayTxt && showPiPCaptions) {
            // Draw gradient background shadow for the text
            ctx.fillStyle = 'rgba(0, 0, 0, 0.6)';
            ctx.fillRect(0, canvas.height - 70, canvas.width, 70);
            
            // Draw text
            ctx.font = 'bold 36px Poppins, sans-serif';
            ctx.fillStyle = '#ffffff';
            ctx.textAlign = 'center';
            
            // Limit characters
            let renderText = displayTxt;
            if (renderText.length > 25) {
                renderText = "..." + renderText.substring(renderText.length - 25);
            }
            ctx.fillText(renderText, canvas.width / 2, canvas.height - 22);
        }
    }
    
    // Rerender loop
    pipAnimationFrame = requestAnimationFrame(renderPiPCanvas);
}

async function startPiP() {
    const video = document.getElementById('pip-video');
    const canvas = document.getElementById('pip-canvas');
    
    // Pipe the canvas visual stream into the hidden video player
    if (!video.srcObject) {
        const stream = canvas.captureStream(30); // 30 FPS Cap
        video.srcObject = stream;
        await video.play();
    }
    
    // Kick off the drawing loop if not already running
    if (!pipAnimationFrame) {
        renderPiPCanvas();
    }
    
    try {
        await video.requestPictureInPicture();
    } catch (err) {
        console.error("Failed to start PiP:", err);
        alert("Picture-in-Picture failed: " + err.message);
    }
}

async function stopPiP() {
    if (document.pictureInPictureElement) {
        try {
            await document.exitPictureInPicture();
        } catch (err) {
            console.error("Error closing PiP:", err);
        }
    }
}

let showPiPCaptions = true;

function togglePiPCaptions() {
    showPiPCaptions = document.getElementById('pip-captions-toggle').checked;
}

function toggleGlobalTyping() {
    const isEnabled = document.getElementById('global-typing-toggle').checked;
    fetch('/api/toggle_typing', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({ enabled: isEnabled })
    })
    .then(response => response.json())
    .then(data => {
        console.log('Global typing set to:', isEnabled);
    })
    .catch(error => console.error('Error toggling typing:', error));
}
