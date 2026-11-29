const form = document.querySelector('#predict-form');
const errorBox = document.querySelector('#error');
const result = document.querySelector('#result');

document.querySelectorAll('input[type="range"]').forEach((input) => {
  const output = document.getElementById(input.dataset.output);
  const update = () => { output.value = input.value; output.textContent = input.value; };
  input.addEventListener('input', update);
  update();
});

document.querySelector('#sample').addEventListener('click', () => {
  const sample = {age: '21', gender: 'Female', country: 'India', academic_level: 'Undergraduate',
    most_used_platform: 'YouTube', purpose_of_use: 'Education', avg_daily_usage_hours: '3.2',
    daily_unlocks: '72', study_hours: '5.5', physical_activity_hours: '1.2',
    sleep_hours_per_night: '7.7', stress_level: 'Low'};
  for (const [name, value] of Object.entries(sample)) form.elements[name].value = value;
  document.querySelectorAll('input[type="range"]').forEach((el) => el.dispatchEvent(new Event('input')));
  errorBox.hidden = true;
});

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  errorBox.hidden = true;
  const button = document.querySelector('#submit');
  button.disabled = true;
  button.querySelector('span:first-child').textContent = 'Putting it together…';
  const data = Object.fromEntries(new FormData(form));
  for (const key of ['age', 'daily_unlocks']) data[key] = Number.parseInt(data[key], 10);
  for (const key of ['avg_daily_usage_hours', 'study_hours', 'physical_activity_hours', 'sleep_hours_per_night']) data[key] = Number.parseFloat(data[key]);
  try {
    const response = await fetch('/api/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)});
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail?.map?.(e => e.msg).join(', ') || payload.detail || 'Please review the information and try again.');
    document.querySelector('#score').textContent = payload.predicted_mental_health_score.toFixed(1);
    document.querySelector('#result-status').textContent = payload.status;
    document.querySelector('#recommendation').textContent = payload.recommendation;
    document.querySelector('#notice').textContent = payload.notice;
    document.querySelector('#meter-fill').style.width = `${payload.predicted_mental_health_score}%`;
    result.hidden = false;
    result.scrollIntoView({behavior:'smooth', block:'nearest'});
  } catch (error) {
    errorBox.textContent = error.message || 'Could not connect. Please try again in a moment.';
    errorBox.hidden = false;
  } finally {
    button.disabled = false;
    button.querySelector('span:first-child').textContent = 'See my snapshot';
  }
});
