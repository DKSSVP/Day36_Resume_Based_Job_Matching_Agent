"use strict";

// =====================================================
// RESUMEMATCH AI - DAY 36
// Frontend to FastAPI Backend Integration
// Version: 5.3.0
// =====================================================

const API_URL = "/api/analyze-resume";
const MAX_FILE_SIZE = 5 * 1024 * 1024;
const ALLOWED_EXTENSIONS = [".pdf", ".docx"];

// -----------------------------------------------------
// DOM ELEMENTS
// -----------------------------------------------------

const elements = {
    form: document.getElementById("resume-form"),
    fileInput: document.getElementById("resume-file"),
    uploadArea: document.getElementById("upload-area"),
    selectedFile: document.getElementById("selected-file"),
    fileName: document.getElementById("file-name"),
    removeFile: document.getElementById("remove-file"),
    analyzeButton: document.getElementById("analyze-button"),

    progressArea: document.getElementById("progress-area"),
    progressMessage: document.getElementById("progress-message"),
    messageArea: document.getElementById("message-area"),

    resumeStatus: document.getElementById("resume-status"),
    jobsCount: document.getElementById("jobs-count"),
    matchesCount: document.getElementById("matches-count"),
    bestMatch: document.getElementById("best-match"),

    profileSection: document.getElementById("profile-section"),
    candidateName: document.getElementById("candidate-name"),
    candidateRole: document.getElementById("candidate-role"),
    candidateExperience: document.getElementById("candidate-experience"),
    candidateLocation: document.getElementById("candidate-location"),
    candidateSkills: document.getElementById("candidate-skills"),
    candidateRoles: document.getElementById("candidate-roles"),

    sourcesSection: document.getElementById("sources-section"),
    naukriStatus: document.getElementById("naukri-status"),
    linkedinStatus: document.getElementById("linkedin-status"),

    resultsSection: document.getElementById("results-section"),
    jobResults: document.getElementById("job-results"),
    emptyResults: document.getElementById("empty-results")
};

let selectedResume = null;

// -----------------------------------------------------
// GENERAL HELPERS
// -----------------------------------------------------

function showElement(element) {
    if (element) {
        element.classList.remove("hidden");
    }
}

function hideElement(element) {
    if (element) {
        element.classList.add("hidden");
    }
}

function setText(element, value, fallback = "Not available") {
    if (element) {
        element.textContent =
            value !== null &&
            value !== undefined &&
            String(value).trim() !== ""
                ? String(value)
                : fallback;
    }
}

function showMessage(message, type = "success") {
    if (!elements.messageArea) return;

    elements.messageArea.textContent = message;
    elements.messageArea.className = "message-area";

    if (type === "success") {
        elements.messageArea.style.background = "#e6f7f0";
        elements.messageArea.style.color = "#16875f";
    } else {
        elements.messageArea.style.background = "#fff0f0";
        elements.messageArea.style.color = "#c0392b";
    }

    showElement(elements.messageArea);
}

function clearMessage() {
    hideElement(elements.messageArea);
}

function setLoading(isLoading, message = "") {
    if (elements.analyzeButton) {
        elements.analyzeButton.disabled = isLoading;
        elements.analyzeButton.textContent = isLoading
            ? "Analyzing Resume..."
            : "Analyze Resume & Find Jobs →";
    }

    if (isLoading) {
        showElement(elements.progressArea);

        if (elements.progressMessage) {
            elements.progressMessage.textContent = message;
        }
    } else {
        hideElement(elements.progressArea);
    }
}

// -----------------------------------------------------
// FILE VALIDATION
// -----------------------------------------------------

function validateFile(file) {
    if (!file) {
        return "Please select a resume file.";
    }

    const extension = file.name
        .substring(file.name.lastIndexOf("."))
        .toLowerCase();

    if (!ALLOWED_EXTENSIONS.includes(extension)) {
        return "Only PDF and DOCX files are supported.";
    }

    if (file.size === 0) {
        return "The selected file is empty.";
    }

    if (file.size > MAX_FILE_SIZE) {
        return "Resume size must not exceed 5 MB.";
    }

    return null;
}

function formatFileSize(bytes) {
    if (bytes < 1024) {
        return `${bytes} B`;
    }

    if (bytes < 1024 * 1024) {
        return `${(bytes / 1024).toFixed(2)} KB`;
    }

    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

// -----------------------------------------------------
// FILE SELECTION
// -----------------------------------------------------

function selectResume(file) {
    clearMessage();

    const error = validateFile(file);

    if (error) {
        selectedResume = null;

        if (elements.fileInput) {
            elements.fileInput.value = "";
        }

        hideElement(elements.selectedFile);
        showMessage(error, "error");
        return;
    }

    selectedResume = file;

    setText(
        elements.fileName,
        `${file.name} (${formatFileSize(file.size)})`
    );

    showElement(elements.selectedFile);
}

if (elements.fileInput) {
    elements.fileInput.addEventListener("change", function () {
        const file = this.files[0];

        if (file) {
            selectResume(file);
        }
    });
}

if (elements.removeFile) {
    elements.removeFile.addEventListener("click", function (event) {
        event.preventDefault();

        selectedResume = null;

        if (elements.fileInput) {
            elements.fileInput.value = "";
        }

        hideElement(elements.selectedFile);
        clearMessage();
    });
}

// -----------------------------------------------------
// DRAG AND DROP
// -----------------------------------------------------

if (elements.uploadArea) {
    elements.uploadArea.addEventListener("dragover", function (event) {
        event.preventDefault();
        this.classList.add("drag-active");
    });

    elements.uploadArea.addEventListener("dragleave", function () {
        this.classList.remove("drag-active");
    });

    elements.uploadArea.addEventListener("drop", function (event) {
        event.preventDefault();
        this.classList.remove("drag-active");

        const file = event.dataTransfer.files[0];

        if (file) {
            selectResume(file);
        }
    });
}

// -----------------------------------------------------
// CANDIDATE PROFILE DISPLAY
// -----------------------------------------------------

function renderSkills(skills) {
    if (!elements.candidateSkills) return;

    elements.candidateSkills.replaceChildren();

    if (!Array.isArray(skills) || skills.length === 0) {
        elements.candidateSkills.textContent = "No skills identified";
        return;
    }

    skills.forEach(skill => {
        const tag = document.createElement("span");
        tag.textContent = String(skill);
        elements.candidateSkills.appendChild(tag);
    });
}

function renderRoles(roles) {
    if (!elements.candidateRoles) return;

    elements.candidateRoles.replaceChildren();

    if (!Array.isArray(roles) || roles.length === 0) {
        elements.candidateRoles.textContent = "No preferred roles identified";
        return;
    }

    roles.forEach(role => {
        const tag = document.createElement("span");
        tag.textContent = String(role);
        elements.candidateRoles.appendChild(tag);
    });
}

function renderCandidateProfile(profile) {
    if (!profile || typeof profile !== "object") {
        throw new Error("The backend did not return a valid candidate profile.");
    }

    showElement(elements.profileSection);

    setText(elements.candidateName, profile.candidate_name);
    setText(elements.candidateRole, profile.current_role);

    const experience = profile.total_experience_years;

    setText(
        elements.candidateExperience,
        experience !== null && experience !== undefined
            ? `${experience} years`
            : null
    );

    setText(elements.candidateLocation, profile.location);

    renderSkills(profile.technical_skills);
    renderRoles(profile.preferred_roles);
}

// -----------------------------------------------------
// JOB SOURCE STATUS
// -----------------------------------------------------

function renderSourceStatus(crawlStatus, searchUrls) {
    showElement(elements.sourcesSection);

    const status = crawlStatus || {};
    const urls = searchUrls || {};

    setText(
        elements.naukriStatus,
        status.Naukri,
        "Not reported"
    );

    setText(
        elements.linkedinStatus,
        status.LinkedIn,
        "Not reported"
    );

    updateSourceLink("Naukri", urls.Naukri);
    updateSourceLink("LinkedIn", urls.LinkedIn);
}

function updateSourceLink(sourceName, url) {
    const statusElement = sourceName === "Naukri"
        ? elements.naukriStatus
        : elements.linkedinStatus;

    if (!statusElement || !url) return;

    const card = statusElement.closest(".source-card");

    if (!card) return;

    let link = card.querySelector(".source-search-link");

    if (!link) {
        link = document.createElement("a");
        link.className = "source-search-link";
        link.textContent = "Open search";
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        card.appendChild(link);
    }

    link.href = url;
}

// -----------------------------------------------------
// JOB MATCH DISPLAY
// -----------------------------------------------------

function createTextElement(tagName, className, value) {
    const element = document.createElement(tagName);

    if (className) {
        element.className = className;
    }

    element.textContent = value || "";

    return element;
}

// -----------------------------------------------------
// MATCH SCORE VALIDATION
// -----------------------------------------------------

function hasReliableMatchScore(job) {
    return (
        job &&
        job.matching_percentage !== null &&
        job.matching_percentage !== undefined &&
        Number.isFinite(Number(job.matching_percentage)) &&
        job.match_status !== "insufficient_job_data" &&
        job.evaluation_method !== "not_evaluated"
    );
}

function formatMatchPercentage(job) {
    if (!hasReliableMatchScore(job)) {
        return "Not evaluated";
    }

    const percentage = Math.max(
        0,
        Math.min(100, Number(job.matching_percentage))
    );

    return `${percentage}% Match`;
}

// -----------------------------------------------------
// MATCH BREAKDOWN
// -----------------------------------------------------

function renderScoreBreakdown(breakdown) {
    const container = document.createElement("div");
    container.className = "match-breakdown";

    const labels = {
        technical_skills: "Technical Skills",
        relevant_experience: "Experience",
        education: "Education",
        job_requirements: "Job Requirements",
        additional_skills: "Additional Skills"
    };

    const maximums = {
        technical_skills: 40,
        relevant_experience: 25,
        education: 15,
        job_requirements: 10,
        additional_skills: 10
    };

    Object.entries(labels).forEach(([key, label]) => {
        const rawScore = Number(breakdown?.[key]);

        const score = Number.isFinite(rawScore)
            ? Math.max(0, Math.min(maximums[key], rawScore))
            : 0;

        const maximum = maximums[key];

        const row = document.createElement("div");
        row.className = "breakdown-row";

        const heading = document.createElement("div");
        heading.className = "breakdown-heading";

        const name = createTextElement("span", "", label);

        const value = createTextElement(
            "span",
            "",
            `${score}/${maximum}`
        );

        heading.append(name, value);

        const track = document.createElement("div");
        track.className = "breakdown-track";

        const fill = document.createElement("div");
        fill.className = "breakdown-fill";

        fill.style.width =
            `${Math.max(0, Math.min(100, score / maximum * 100))}%`;

        track.appendChild(fill);
        row.append(heading, track);
        container.appendChild(row);
    });

    return container;
}

// -----------------------------------------------------
// SKILL LIST
// -----------------------------------------------------

function renderSkillList(title, skills) {
    const section = document.createElement("div");
    section.className = "job-skill-section";

    section.appendChild(
        createTextElement("h4", "", title)
    );

    const list = document.createElement("div");
    list.className = "skill-list";

    if (!Array.isArray(skills) || skills.length === 0) {
        list.textContent = "None listed";
    } else {
        skills.forEach(skill => {
            const tag = document.createElement("span");
            tag.textContent = String(skill);
            list.appendChild(tag);
        });
    }

    section.appendChild(list);

    return section;
}

// -----------------------------------------------------
// JOB CARD
// -----------------------------------------------------

function createJobCard(job, index) {
    const card = document.createElement("article");
    card.className = "job-card";

    const header = document.createElement("div");
    header.className = "job-card-header";

    const information = document.createElement("div");

    information.appendChild(
        createTextElement(
            "h3",
            "job-title",
            job.job_title || "Untitled position"
        )
    );

    information.appendChild(
        createTextElement(
            "p",
            "job-company",
            job.company || "Company not specified"
        )
    );

    const scoreBadge = createTextElement(
        "div",
        "match-score",
        formatMatchPercentage(job)
    );

    if (!hasReliableMatchScore(job)) {
        scoreBadge.classList.add("match-not-evaluated");
    }

    header.append(information, scoreBadge);
    card.appendChild(header);

    // -------------------------------------------------
    // JOB METADATA
    // -------------------------------------------------

    const metadata = document.createElement("div");
    metadata.className = "job-metadata";

    [
        job.location || "Location not specified",
        job.salary || "Salary not specified",
        job.experience_gap || "Experience gap not specified",
        job.source || "Source not specified"
    ].forEach(item => {
        metadata.appendChild(
            createTextElement("span", "job-meta-item", item)
        );
    });

    card.appendChild(metadata);

    // -------------------------------------------------
    // EVALUATED JOB
    // -------------------------------------------------

    if (hasReliableMatchScore(job)) {
        card.appendChild(
            createTextElement(
                "h4",
                "breakdown-title",
                "Match Breakdown"
            )
        );

        card.appendChild(
            renderScoreBreakdown(job.score_breakdown || {})
        );

        card.appendChild(
            renderSkillList("Matched Skills", job.matched_skills)
        );

        card.appendChild(
            renderSkillList("Missing Skills", job.missing_skills)
        );

    } else {

        // -------------------------------------------------
        // INSUFFICIENT JOB DATA
        // -------------------------------------------------

        const unavailable = document.createElement("div");
        unavailable.className = "job-explanation";

        unavailable.appendChild(
            createTextElement(
                "h4",
                "",
                "Match Evaluation Unavailable"
            )
        );

        unavailable.appendChild(
            createTextElement(
                "p",
                "",
                job.explanation ||
                "The vacancy description and requirements could not be retrieved. A reliable match percentage cannot be calculated."
            )
        );

        card.appendChild(unavailable);
    }

    // -------------------------------------------------
    // AI EXPLANATION
    // -------------------------------------------------

    if (
        hasReliableMatchScore(job) &&
        job.explanation
    ) {
        const explanation = document.createElement("div");
        explanation.className = "job-explanation";

        explanation.appendChild(
            createTextElement("h4", "", "AI Match Explanation")
        );

        explanation.appendChild(
            createTextElement("p", "", job.explanation)
        );

        card.appendChild(explanation);
    }

    // -------------------------------------------------
    // JOB LINK
    // -------------------------------------------------

    if (job.job_url) {
        try {
            const parsedUrl = new URL(job.job_url);

            if (
                ["https:", "http:"].includes(parsedUrl.protocol) &&
                (
                    parsedUrl.hostname === "linkedin.com" ||
                    parsedUrl.hostname.endsWith(".linkedin.com") ||
                    parsedUrl.hostname === "naukri.com" ||
                    parsedUrl.hostname.endsWith(".naukri.com")
                )
            ) {
                const link = document.createElement("a");

                link.className = "job-apply-link";
                link.href = parsedUrl.href;
                link.target = "_blank";
                link.rel = "noopener noreferrer";
                link.textContent = "View Job →";

                card.appendChild(link);
            }

        } catch {
            // Do not render an invalid job URL.
        }
    }

    card.dataset.rank = String(index + 1);

    return card;
}

// -----------------------------------------------------
// JOB RESULTS
// -----------------------------------------------------

function renderJobResults(matches) {
    if (!elements.jobResults) return;

    elements.jobResults.replaceChildren();

    const validMatches = Array.isArray(matches)
        ? matches.filter(match => match && typeof match === "object")
        : [];

    if (validMatches.length === 0) {
        if (elements.emptyResults) {
            elements.emptyResults.textContent =
                "No job matches were returned. The connected job portals may not have provided accessible vacancy information.";

            showElement(elements.emptyResults);
        } else {
            elements.jobResults.textContent =
                "No job matches were returned.";
        }

        return;
    }

    hideElement(elements.emptyResults);

    validMatches.forEach((job, index) => {
        elements.jobResults.appendChild(
            createJobCard(job, index)
        );
    });
}

// -----------------------------------------------------
// DASHBOARD SUMMARY
// -----------------------------------------------------

function updateDashboard(data) {
    setText(
        elements.resumeStatus,
        "Uploaded"
    );

    setText(
        elements.jobsCount,
        data.total_jobs_discovered ?? 0
    );

    const matches = Array.isArray(data.ranked_matches)
        ? data.ranked_matches
        : [];

    const evaluatedMatches = matches.filter(
        hasReliableMatchScore
    );

    setText(
        elements.matchesCount,
        data.total_matches_evaluated ??
        evaluatedMatches.length
    );

    const highestScore = evaluatedMatches.length > 0
        ? `${Math.max(
            ...evaluatedMatches.map(
                job => Number(job.matching_percentage)
            )
        )}%`
        : "--";

    setText(elements.bestMatch, highestScore);
}

// -----------------------------------------------------
// BACKEND ERROR HANDLING
// -----------------------------------------------------

async function getErrorMessage(response) {
    try {
        const data = await response.json();

        if (typeof data.detail === "string") {
            return data.detail;
        }

        return data.message || `Request failed (${response.status}).`;

    } catch {
        return `Server returned an error (${response.status}).`;
    }
}

// -----------------------------------------------------
// MAIN RESUME ANALYSIS
// -----------------------------------------------------

async function analyzeResume() {
    clearMessage();

    if (!selectedResume) {
        showMessage(
            "Please upload your PDF or DOCX resume first.",
            "error"
        );

        return;
    }

    const validationError = validateFile(selectedResume);

    if (validationError) {
        showMessage(validationError, "error");
        return;
    }

    const formData = new FormData();

    // Must match the FastAPI parameter name: resume
    formData.append("resume", selectedResume);

    setLoading(true, "Uploading resume...");

    try {
        if (elements.resumeStatus) {
            elements.resumeStatus.textContent = "Processing...";
        }

        setLoading(
            true,
            "Extracting candidate information with Groq..."
        );

        const response = await fetch(API_URL, {
            method: "POST",
            body: formData
        });

        if (!response.ok) {
            throw new Error(
                await getErrorMessage(response)
            );
        }

        setLoading(
            true,
            "Processing job discovery and AI matching with Groq..."
        );

        const data = await response.json();

        if (data.status !== "success") {
            throw new Error(
                data.message || "Resume analysis was not successful."
            );
        }

        // -------------------------------------------------
        // DISPLAY BACKEND RESPONSE
        // -------------------------------------------------

        renderCandidateProfile(data.candidate_profile);

        renderSourceStatus(
            data.crawl_status,
            data.search_urls
        );

        updateDashboard(data);

        renderJobResults(data.ranked_matches);

        if (elements.resultsSection) {
            showElement(elements.resultsSection);
        }

        const matches = Array.isArray(data.ranked_matches)
            ? data.ranked_matches
            : [];

        const evaluatedCount = matches.filter(
            hasReliableMatchScore
        ).length;

        const notEvaluatedCount =
            matches.length - evaluatedCount;

        if (matches.length > 0) {
            let message =
                `Analysis completed! ${data.total_jobs_discovered} jobs discovered. ` +
                `${evaluatedCount} jobs evaluated.`;

            if (notEvaluatedCount > 0) {
                message +=
                    ` ${notEvaluatedCount} jobs could not be evaluated because vacancy details were unavailable.`;
            }

            showMessage(message, "success");

        } else {
            showMessage(
                "Resume analysis completed, but no job matches were returned. Check the portal crawl status below.",
                "success"
            );
        }

        if (elements.profileSection) {
            elements.profileSection.scrollIntoView({
                behavior: "smooth",
                block: "start"
            });
        }

    } catch (error) {
        console.error("Resume analysis error:", error);

        setText(
            elements.resumeStatus,
            "Analysis Failed"
        );

        showMessage(
            error.message || "An unexpected error occurred.",
            "error"
        );

    } finally {
        setLoading(false);
    }
}

// -----------------------------------------------------
// FORM SUBMISSION
// -----------------------------------------------------

if (elements.form) {
    elements.form.addEventListener("submit", function (event) {
        event.preventDefault();
        analyzeResume();
    });

} else if (elements.analyzeButton) {
    elements.analyzeButton.addEventListener("click", function (event) {
        event.preventDefault();
        analyzeResume();
    });
}

// -----------------------------------------------------
// NAVIGATION
// -----------------------------------------------------

function scrollToSection(sectionId) {
    const section = document.getElementById(sectionId);

    if (!section) return;

    section.scrollIntoView({
        behavior: "smooth",
        block: "start"
    });
}

document.querySelectorAll("[data-scroll-to]").forEach(button => {
    button.addEventListener("click", function () {
        const target = this.dataset.scrollTo;

        if (target) {
            scrollToSection(target);
        }
    });
});

// -----------------------------------------------------
// RESET DASHBOARD
// -----------------------------------------------------

function resetDashboard() {
    selectedResume = null;

    if (elements.fileInput) {
        elements.fileInput.value = "";
    }

    hideElement(elements.selectedFile);
    hideElement(elements.profileSection);
    hideElement(elements.sourcesSection);
    hideElement(elements.resultsSection);
    hideElement(elements.emptyResults);

    if (elements.jobResults) {
        elements.jobResults.replaceChildren();
    }

    setText(elements.resumeStatus, "Not uploaded");
    setText(elements.jobsCount, "0");
    setText(elements.matchesCount, "0");
    setText(elements.bestMatch, "--");

    clearMessage();

    if (elements.analyzeButton) {
        elements.analyzeButton.disabled = false;
        elements.analyzeButton.textContent =
            "Analyze Resume & Find Jobs →";
    }
}

// -----------------------------------------------------
// INITIALIZATION
// -----------------------------------------------------

document.addEventListener("DOMContentLoaded", function () {
    console.log(
        "ResumeMatch AI frontend initialized successfully."
    );

    console.log("Frontend version: 5.3.0");
    console.log("AI provider: Groq");
    console.log("Supported resume formats: PDF, DOCX");
    console.log("Job portals: Naukri, LinkedIn");
});

// =====================================================
// END OF SCRIPT
// =====================================================