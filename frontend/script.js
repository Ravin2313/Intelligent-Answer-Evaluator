const API_URL = 'http://localhost:8000';

// DOM Elements
const subjectInput = document.getElementById('subject');
const questionInput = document.getElementById('question');
const referenceAnswerInput = document.getElementById('referenceAnswer');
const studentAnswerInput = document.getElementById('studentAnswer');
const maxMarksInput = document.getElementById('maxMarks');
const evaluateBtn = document.getElementById('evaluateBtn');
const errorDiv = document.getElementById('error');
const loadingDiv = document.getElementById('loading');
const resultsDiv = document.getElementById('results');

// Event Listener
evaluateBtn.addEventListener('click', handleEvaluate);

async function handleEvaluate() {
    // Validation
    if (!questionInput.value || !referenceAnswerInput.value || !studentAnswerInput.value) {
        showError('Please fill all fields');
        return;
    }

    // Reset UI
    hideError();
    hideResults();
    showLoading();
    evaluateBtn.disabled = true;

    try {
        const response = await fetch(`${API_URL}/evaluate`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                subject: subjectInput.value,
                question: questionInput.value,
                student_answer: studentAnswerInput.value,
                reference_answer: referenceAnswerInput.value,
                max_marks: parseInt(maxMarksInput.value)
            })
        });

        if (!response.ok) {
            throw new Error('Evaluation failed');
        }

        const result = await response.json();
        displayResults(result);
    } catch (error) {
        showError('Evaluation failed. Please check if backend is running.');
    } finally {
        hideLoading();
        evaluateBtn.disabled = false;
    }
}

function displayResults(result) {
    // AI Used Badge
    document.getElementById('aiUsed').textContent = result.ai_used;

    // Score Cards
    document.getElementById('scoreValue').textContent = `${result.total_score}/${result.max_marks}`;
    document.getElementById('percentageValue').textContent = `${result.percentage}%`;
    
    // Grade
    const grade = getGrade(result.percentage);
    const gradeElement = document.getElementById('gradeValue');
    gradeElement.textContent = grade;
    gradeElement.className = `score-value grade-${grade.toLowerCase()}`;

    // Breakdown
    const breakdownItems = document.getElementById('breakdownItems');
    breakdownItems.innerHTML = '';
    
    // Define max values for each parameter
    const maxValues = {
        'concept_coverage': result.max_marks * 0.3,
        'depth': result.max_marks * 0.3,
        'keywords': result.max_marks * 0.2,
        'logical_flow': result.max_marks * 0.2
    };
    
    Object.entries(result.breakdown).forEach(([key, value]) => {
        const maxValue = maxValues[key] || result.max_marks * 0.25;
        const percentage = Math.min((value / maxValue) * 100, 100); // Cap at 100%
        
        const itemDiv = document.createElement('div');
        itemDiv.className = 'breakdown-item';
        itemDiv.innerHTML = `
            <div class="breakdown-header">
                <span class="breakdown-label">${key.replace('_', ' ')}</span>
                <span class="breakdown-value">${value.toFixed(2)} / ${maxValue.toFixed(1)}</span>
            </div>
            <div class="progress-bar">
                <div class="progress-fill" style="width: ${percentage}%"></div>
            </div>
        `;
        breakdownItems.appendChild(itemDiv);
    });

    // Feedback
    document.getElementById('feedbackText').textContent = result.feedback;

    // Show Results
    showResults();
}

function getGrade(percentage) {
    if (percentage >= 80) return 'A';
    if (percentage >= 60) return 'B';
    if (percentage >= 40) return 'C';
    return 'D';
}

function showError(message) {
    errorDiv.textContent = `❌ ${message}`;
    errorDiv.classList.remove('hidden');
}

function hideError() {
    errorDiv.classList.add('hidden');
}

function showLoading() {
    loadingDiv.classList.remove('hidden');
}

function hideLoading() {
    loadingDiv.classList.add('hidden');
}

function showResults() {
    resultsDiv.classList.remove('hidden');
}

function hideResults() {
    resultsDiv.classList.add('hidden');
}
