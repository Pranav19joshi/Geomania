const $ = (id) => document.getElementById(id);

const fileInput = $('file-input');
const dropZone = $('drop-zone');
const preview = $('preview');
const photo = $('photo');
const imagePreview = $('image-preview');
const predictBtn = $('predict-btn');
const resetBtn = $('reset-btn');
const errorMessage = $('error-message');
const result = $('result');

let selectedFile = null;
let busy = false;
let map = null;
let marker = null;

function showError(message) {
    errorMessage.textContent = message;
    errorMessage.hidden = false;
}

function setBusy(value) {
    busy = value;
    predictBtn.disabled = value;
    resetBtn.disabled = value;
    predictBtn.textContent = value ? 'Searching…' : 'Find location';
    photo.classList.toggle('loading', value);
}

function clearResult() {
    errorMessage.hidden = true;
    result.hidden = true;
    document.body.classList.remove('has-result');
}

function handleFile(file) {
    if (busy || !file) return;
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) {
        showError('Please choose a JPG, PNG or WEBP image.');
        return;
    }

    clearResult();
    URL.revokeObjectURL(imagePreview.src);
    selectedFile = file;
    imagePreview.src = URL.createObjectURL(file);
    dropZone.hidden = true;
    preview.hidden = false;
}

dropZone.addEventListener('click', () => fileInput.click());

fileInput.addEventListener('change', () => {
    handleFile(fileInput.files[0]);
    fileInput.value = ''; // so the same photo can be picked again
});

// Accept drops anywhere, so a near miss doesn't open the image in the tab.
window.addEventListener('dragover', (e) => {
    e.preventDefault();
    document.body.classList.add('dragging');
});

window.addEventListener('dragleave', (e) => {
    if (!e.relatedTarget) document.body.classList.remove('dragging');
});

window.addEventListener('drop', (e) => {
    e.preventDefault();
    document.body.classList.remove('dragging');
    handleFile(e.dataTransfer.files[0]);
});

function showUpload() {
    clearResult();
    selectedFile = null;
    preview.hidden = true;
    dropZone.hidden = false;
}

resetBtn.addEventListener('click', showUpload);

imagePreview.addEventListener('error', () => {
    showUpload();
    showError("That file couldn't be opened as an image.");
});

predictBtn.addEventListener('click', async () => {
    if (!selectedFile || busy) return;

    clearResult();
    setBusy(true);

    const formData = new FormData();
    formData.append('image', selectedFile);

    try {
        const response = await fetch('/predict', { method: 'POST', body: formData });
        if (!response.ok) {
            const body = await response.json().catch(() => ({}));
            throw new Error(body.detail || `Server error: ${response.status}`);
        }
        showResult(await response.json());
    } catch (err) {
        showError(err.message);
    } finally {
        setBusy(false);
    }
});

function showResult({ latitude, longitude }) {
    $('res-lat').textContent = latitude.toFixed(5);
    $('res-lon').textContent = longitude.toFixed(5);
    $('osm-link').href =
        `https://www.openstreetmap.org/?mlat=${latitude}&mlon=${longitude}#map=12/${latitude}/${longitude}`;

    // Show the card first: Leaflet needs a visible element to size itself.
    result.hidden = false;
    document.body.classList.add('has-result');
    showOnMap([latitude, longitude]);

    if (window.matchMedia('(max-width: 860px)').matches) {
        result.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
}

// If Leaflet could not load, the coordinates and buttons still work.
function showOnMap(position) {
    if (!window.L) return;
    if (!map) {
        map = L.map('map', { zoomControl: false });
        L.control.zoom({ position: 'bottomright' }).addTo(map);
        L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
            attribution: '© OpenStreetMap contributors'
        }).addTo(map);
        marker = L.marker(position, {
            icon: L.divIcon({ className: 'marker', html: '<span></span>', iconSize: [18, 18] })
        }).addTo(map);
    }
    map.invalidateSize();
    map.setView(position, 6, { animate: false });
    marker.setLatLng(position);
}

$('copy-btn').addEventListener('click', async (e) => {
    const button = e.currentTarget;
    try {
        await navigator.clipboard.writeText(`${$('res-lat').textContent}, ${$('res-lon').textContent}`);
        button.textContent = 'Copied';
    } catch {
        button.textContent = 'Copy failed';
    }
    setTimeout(() => { button.textContent = 'Copy'; }, 2000);
});
