const form = document.getElementById("upload-form");
const fileInput = document.getElementById("file-input");
const preview = document.getElementById("preview");
const results = document.getElementById("results");

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = fileInput.files[0];
  if (!file) {
    results.innerHTML = "<p>Please choose an image first.</p>";
    return;
  }

  const formData = new FormData();
  formData.append("file", file);

  preview.innerHTML = "<p>Analyzing image...</p>";
  results.innerHTML = "";

  try {
    const response = await fetch("/predict", {
      method: "POST",
      body: formData,
    });
    const data = await response.json();

    const reader = new FileReader();
    reader.onload = (e) => {
      preview.innerHTML = `<img src="${e.target.result}" alt="Uploaded preview" />`;
    };
    reader.readAsDataURL(file);

    if (!response.ok) {
      results.innerHTML = `<p>${data.detail || "Prediction failed."}</p>`;
      return;
    }

    results.innerHTML = data.results
      .map(
        (item) => `
          <div class="result-item">
            <strong>${item.class}</strong>
            <div>${item.confidence}% confidence</div>
          </div>
        `,
      )
      .join("");
  } catch (error) {
    results.innerHTML = `<p>Prediction failed: ${error.message}</p>`;
  }
});
