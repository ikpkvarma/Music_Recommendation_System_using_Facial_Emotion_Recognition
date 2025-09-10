const video = document.getElementById('video');
let stream;

document.getElementById('start').addEventListener('click', async () => {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = stream;
    await video.play();
  } catch (err) {
    alert('Camera access denied: ' + err);
  }
});

document.getElementById('capture').addEventListener('click', async () => {
  if (!stream) {
    alert('Start camera first.');
    return;
  }

  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth || 480;
  canvas.height = video.videoHeight || 360;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(video, 0, 0);
  const dataURL = canvas.toDataURL('image/jpeg');
  document.getElementById('preview').src = dataURL;

  const form = new FormData();
  form.append('image', dataURL);

  const res = await fetch('/predict', { method: 'POST', body: form });
  const json = await res.json();

  if (json.error) {
    document.getElementById('emotion_label').textContent = 'Error';
    document.getElementById('songs-list').innerHTML = '';
    return;
  }

  document.getElementById('emotion_label').textContent = json.emotion;

  const songsDiv = document.getElementById('songs-list');
  songsDiv.innerHTML = '';
  json.songs.forEach(s => {
    const p = document.createElement('p');
    const a = document.createElement('a');
    a.href = s.url;
    a.textContent = s.name;
    a.target = '_blank';
    p.appendChild(a);
    songsDiv.appendChild(p);
  });
});
