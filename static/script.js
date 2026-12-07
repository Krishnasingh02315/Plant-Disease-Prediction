const fileInput = document.getElementById("file-input");
const previewContainer = document.getElementById("preview-container");
const preview = document.getElementById("preview");
const fileName = document.getElementById("file-name");
const uploadArea = document.querySelector(".upload-area");
const uploadForm = document.getElementById("upload-form");
const uploadStatus = document.getElementById("upload-status");
const removeButton = document.getElementById("remove-image");
const submitButton = document.getElementById("predict-button");
let previewUrl = null;

const navLinks = document.querySelectorAll(".navbar nav a[href^='#']");
if ("IntersectionObserver" in window && navLinks.length) {
    const sections = Array.from(navLinks)
        .map((link) => document.querySelector(link.getAttribute("href")))
        .filter(Boolean);
    const sectionObserver = new IntersectionObserver((entries) => {
        entries.forEach((entry) => {
            if (!entry.isIntersecting) return;
            navLinks.forEach((link) => {
                const active = link.hash === `#${entry.target.id}`;
                link.classList.toggle("active", active);
                if (active) link.setAttribute("aria-current", "location");
                else link.removeAttribute("aria-current");
            });
        });
    }, { rootMargin: "-100px 0px -65% 0px", threshold: 0 });
    sections.forEach((section) => sectionObserver.observe(section));
}

function clearPreview() {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = null;
    preview.removeAttribute("src");
    fileInput.value = "";
    previewContainer.style.display = "none";
}

function displayImage(file) {
    if (!file) return false;
    if (!["image/jpeg", "image/png"].includes(file.type)) {
        uploadStatus.textContent = "Choose a JPEG or PNG image.";
        clearPreview();
        return false;
    }
    if (file.size > 5 * 1024 * 1024) {
        uploadStatus.textContent = "This image is larger than the 5 MB limit.";
        clearPreview();
        return false;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl;
    fileName.textContent = file.name;
    previewContainer.style.display = "flex";
    uploadStatus.textContent = "Image ready for analysis.";
    return true;
}

fileInput.addEventListener("change", () => displayImage(fileInput.files[0]));
removeButton.addEventListener("click", clearPreview);

uploadArea.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        fileInput.click();
    }
});

["dragenter", "dragover"].forEach((eventName) => {
    uploadArea.addEventListener(eventName, (event) => {
        event.preventDefault();
        uploadArea.classList.add("is-dragging");
    });
});

["dragleave", "drop"].forEach((eventName) => {
    uploadArea.addEventListener(eventName, (event) => {
        event.preventDefault();
        uploadArea.classList.remove("is-dragging");
    });
});

uploadArea.addEventListener("drop", (event) => {
    const file = event.dataTransfer.files[0];
    if (!file || !displayImage(file)) return;
    const transfer = new DataTransfer();
    transfer.items.add(file);
    fileInput.files = transfer.files;
});

uploadForm.addEventListener("submit", (event) => {
    const file = fileInput.files[0];
    if (!file || !displayImage(file)) {
        event.preventDefault();
        return;
    }
    submitButton.disabled = true;
    submitButton.textContent = "Analyzing leaf...";
    uploadStatus.textContent = "Analyzing your image. This may take a few seconds.";
});

document.querySelectorAll(".delete-form").forEach((form) => {
    form.addEventListener("submit", (event) => {
        if (!window.confirm(form.dataset.confirm)) event.preventDefault();
    });
});
