function initializePredictorWizard() {
    const form = document.getElementById('predictorWizardForm');
    if (!form) {
        return;
    }

    const steps = Array.from(form.querySelectorAll('.form-step'));
    const nextBtn = document.getElementById('nextStepBtn');
    const prevBtn = document.getElementById('prevStepBtn');
    const submitBtn = document.getElementById('submitWizardBtn');
    const stepperItems = Array.from(document.querySelectorAll('#predictorStepper .stepper-item'));
    const stepperProgress = document.getElementById('predictorStepperProgress');
    const skillsHiddenInput = document.getElementById('specifiedSkillsHidden');
    const skillsTextInput = document.getElementById('specifiedSkillsInput');
    const certificateInput = document.getElementById('certificatesInput');
    const certificateFileText = document.getElementById('certificateFileText');
    const rangeInputs = Array.from(form.querySelectorAll('input[type="range"]'));
    const customSelects = Array.from(form.querySelectorAll('[data-custom-select]'));
    const numberInputs = Array.from(form.querySelectorAll('input[type="number"][data-zero-default="true"]'));

    let currentStep = 0;

    const validateCurrentStep = () => {
        const fields = steps[currentStep].querySelectorAll('input, select, textarea');
        for (const field of fields) {
            if (field.disabled || field.type === 'file') {
                continue;
            }
            if (field.type === 'hidden' && field.dataset.validateHidden !== 'true') {
                continue;
            }
            if (field.type === 'hidden' && field.dataset.validateHidden === 'true' && !String(field.value || '').trim()) {
                const customSelect = field.closest('[data-custom-select]');
                const trigger = customSelect ? customSelect.querySelector('[data-select-trigger]') : null;
                if (trigger) {
                    trigger.focus();
                }
                return false;
            }
            if (!field.checkValidity()) {
                field.reportValidity();
                return false;
            }
        }
        return true;
    };

    const syncRangeFill = (input) => {
        const min = Number(input.min || 0);
        const max = Number(input.max || 100);
        const value = Number(input.value || 0);
        const percent = ((value - min) / (max - min)) * 100;
        input.style.setProperty('--range-fill', `${percent}%`);

        const valueBadge = document.querySelector(`[data-range-value-for="${input.name}"]`);
        if (valueBadge) {
            valueBadge.textContent = input.value;
        }
    };

    const syncCertificateText = () => {
        if (!certificateInput || !certificateFileText) {
            return;
        }
        const files = Array.from(certificateInput.files || []);
        if (!files.length) {
            certificateFileText.textContent = 'No file chosen';
            return;
        }
        if (files.length === 1) {
            certificateFileText.textContent = files[0].name;
            return;
        }
        certificateFileText.textContent = `${files.length} files selected`;
    };

    const syncSpecifiedSkills = () => {
        if (!skillsHiddenInput) {
            return;
        }
        skillsHiddenInput.value = skillsTextInput ? String(skillsTextInput.value || '').trim() : '';
    };

    const closeAllCustomSelects = (except = null) => {
        customSelects.forEach((select) => {
            if (select === except) {
                return;
            }
            select.classList.remove('open');
            const trigger = select.querySelector('[data-select-trigger]');
            if (trigger) {
                trigger.setAttribute('aria-expanded', 'false');
            }
        });
    };

    customSelects.forEach((customSelect) => {
        const trigger = customSelect.querySelector('[data-select-trigger]');
        const label = customSelect.querySelector('[data-select-label]');
        const valueInput = customSelect.querySelector('[data-custom-value]');
        const optionButtons = Array.from(customSelect.querySelectorAll('[data-value]'));

        if (!trigger || !label || !valueInput || !optionButtons.length) {
            return;
        }

        trigger.addEventListener('click', () => {
            const willOpen = !customSelect.classList.contains('open');
            closeAllCustomSelects(customSelect);
            customSelect.classList.toggle('open', willOpen);
            trigger.setAttribute('aria-expanded', String(willOpen));
        });

        optionButtons.forEach((optionButton) => {
            optionButton.addEventListener('click', () => {
                valueInput.value = optionButton.dataset.value || '';
                label.textContent = optionButton.textContent || '';
                closeAllCustomSelects();
            });
        });
    });

    document.addEventListener('click', (event) => {
        if (!form.contains(event.target)) {
            closeAllCustomSelects();
            return;
        }
        const clickedInsideSelect = event.target.closest('[data-custom-select]');
        if (!clickedInsideSelect) {
            closeAllCustomSelects();
        }
    });

    const stepNames = ['Basic Details', 'Academic Details', 'Core Performance Details', 'Technical Details', 'Additional Details'];

    const updateWizardUI = () => {
        steps.forEach((step, index) => {
            step.classList.toggle('active', index === currentStep);
        });

        stepperItems.forEach((item, index) => {
            item.classList.toggle('active', index === currentStep);
            item.classList.toggle('completed', index < currentStep);
        });

        const percent = (currentStep / (steps.length - 1)) * 100;
        if (stepperProgress) {
            stepperProgress.style.width = `${percent}%`;
        }

        prevBtn.style.display = currentStep === 0 ? 'none' : 'inline-flex';
        nextBtn.style.display = currentStep === steps.length - 1 ? 'none' : 'inline-flex';
        submitBtn.style.display = currentStep === steps.length - 1 ? 'inline-flex' : 'none';
    };

    nextBtn.addEventListener('click', () => {
        if (!validateCurrentStep()) {
            return;
        }
        if (currentStep < steps.length - 1) {
            currentStep += 1;
            updateWizardUI();
        }
    });

    prevBtn.addEventListener('click', () => {
        if (currentStep > 0) {
            currentStep -= 1;
            updateWizardUI();
        }
    });

    rangeInputs.forEach((input) => {
        syncRangeFill(input);
        input.addEventListener('input', () => syncRangeFill(input));
    });

    numberInputs.forEach((input) => {
        input.addEventListener('focus', () => {
            if (String(input.value) === '0') {
                input.value = '';
            }
        });

        input.addEventListener('blur', () => {
            if (!String(input.value || '').trim()) {
                input.value = '0';
            }
        });
    });

    if (certificateInput) {
        certificateInput.addEventListener('change', syncCertificateText);
    }

    if (skillsTextInput) {
        skillsTextInput.addEventListener('input', syncSpecifiedSkills);
    }

    form.addEventListener('submit', (event) => {
        syncSpecifiedSkills();
        if (!validateCurrentStep()) {
            event.preventDefault();
        }
    });

    syncSpecifiedSkills();
    syncCertificateText();
    updateWizardUI();
}

// Initialize page-specific components
document.addEventListener('DOMContentLoaded', function () {
    initializePredictorWizard();
});
