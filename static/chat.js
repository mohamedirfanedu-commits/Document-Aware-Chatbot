document.addEventListener('DOMContentLoaded', () => {
    const uploadBtn = document.getElementById('btn-upload');
    const fileInput = document.getElementById('file-upload');
    const uploadStatus = document.getElementById('upload-status');
    
    const sendBtn = document.getElementById('btn-send');
    const userInput = document.getElementById('user-input');
    const messagesContainer = document.getElementById('messages');

    let currentDocId = null;
    let currentSessionId = generateUUID();

    function generateUUID() {
        return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, c => {
            const r = Math.random() * 16 | 0, v = c === 'x' ? r : (r & 0x3 | 0x8);
            return v.toString(16);
        });
    }

    function addMessage(text, sender, sources = []) {
        const div = document.createElement('div');
        div.className = `message ${sender}-message`;
        
        // Convert newlines to breaks
        let content = text.replace(/\n/g, '<br>');
        
        if (sources && sources.length > 0) {
            content += `<span class="sources">Sources: ${sources.join(', ')}</span>`;
        }
        
        div.innerHTML = content;
        messagesContainer.appendChild(div);
        messagesContainer.scrollTop = messagesContainer.scrollHeight;
    }

    // --- 1. HANDLE UPLOAD ---
    uploadBtn.addEventListener('click', async () => {
        const file = fileInput.files[0];
        if (!file) {
            alert("Please choose a file first!");
            return;
        }

        // UI Updates
        uploadBtn.disabled = true;
        uploadBtn.innerHTML = 'Processing... <span class="spinner"></span>';
        uploadStatus.textContent = `Uploading: ${file.name}...`;

        const formData = new FormData();
        formData.append('file', file);

        try {
            const response = await fetch('/upload', {
                method: 'POST',
                body: formData
            });
            const data = await response.json();

            if (response.ok) {
                currentDocId = data.doc_id;
                uploadStatus.innerHTML = `<span style="color: #4ade80">✔ Ready! ${file.name} indexed (${data.chunks_count} chunks).</span>`;
                uploadBtn.innerHTML = 'Uploaded';
                
                // Enable Chat
                userInput.disabled = false;
                sendBtn.disabled = false;
                sendBtn.classList.add('active'); // Turn button blue
                addMessage(`I have read <b>${file.name}</b>. Ask me anything about it!`, 'bot');
            } else {
                throw new Error(data.error || "Upload failed");
            }
        } catch (error) {
            console.error(error);
            uploadStatus.textContent = `❌ Error: ${error.message}`;
            uploadBtn.disabled = false;
            uploadBtn.innerHTML = 'Upload & Process';
        }
    });

    // --- 2. HANDLE CHAT ---
    sendBtn.addEventListener('click', sendMessage);
    userInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') sendMessage();
    });

    async function sendMessage() {
        const text = userInput.value.trim();
        if (!text) return;
        if (!currentDocId) {
            alert("Please upload a document first.");
            return;
        }

        addMessage(text, 'user');
        userInput.value = '';
        
        // Loading state
        const loadingDiv = document.createElement('div');
        loadingDiv.className = 'message bot-message';
        loadingDiv.innerHTML = 'Thinking... <span class="spinner"></span>';
        messagesContainer.appendChild(loadingDiv);
        messagesContainer.scrollTop = messagesContainer.scrollHeight;

        try {
            const response = await fetch('/ask', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    doc_id: currentDocId,
                    question: text,
                    session_id: currentSessionId
                })
            });
            const data = await response.json();

            // Remove loading spinner
            messagesContainer.removeChild(loadingDiv);

            if (response.ok) {
                addMessage(data.answer, 'bot', data.sources);
            } else {
                addMessage(`Error: ${data.error}`, 'bot');
            }
        } catch (error) {
            messagesContainer.removeChild(loadingDiv);
            addMessage("Network Error: Could not reach server.", 'bot');
        }
    }
});