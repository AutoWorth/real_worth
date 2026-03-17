/**
 * predict.js — Client-side form validation + brand-model cascading dropdown
 */

document.addEventListener('DOMContentLoaded', function () {
    const form = document.getElementById('predict-form');
    if (!form) return;

    // ── Form Validation ─────────────────────────────────────────
    form.addEventListener('submit', function (e) {
        // Clear previous errors
        form.querySelectorAll('.field-error').forEach(el => el.remove());
        form.querySelectorAll('.input-error').forEach(el => el.classList.remove('input-error'));

        let valid = true;

        // Validate all number inputs
        form.querySelectorAll('input[type="number"]').forEach(input => {
            const val = parseFloat(input.value);
            const min = parseFloat(input.min);
            const max = parseFloat(input.max);
            const label = input.closest('div').querySelector('label').textContent.trim();

            if (isNaN(val)) {
                showError(input, label + ' is required');
                valid = false;
            } else if (val < min || val > max) {
                showError(input, label + ' must be between ' + min + ' and ' + max);
                valid = false;
            }
        });

        // Validate all selects
        form.querySelectorAll('select').forEach(select => {
            if (!select.value) {
                const label = select.closest('div').querySelector('label').textContent.trim();
                showError(select, 'Please select ' + label);
                valid = false;
            }
        });

        if (!valid) {
            e.preventDefault();
        }
    });

    function showError(element, message) {
        element.classList.add('input-error');
        const errorDiv = document.createElement('div');
        errorDiv.className = 'field-error text-red-500 text-xs mt-1';
        errorDiv.textContent = message;
        element.parentNode.appendChild(errorDiv);
    }

    // ── Brand-Model Cascading Dropdown ──────────────────────────
    const brandSelect = document.getElementById('brand');
    const modelSelect = document.getElementById('model');

    if (brandSelect && modelSelect) {
        // Store all original model options
        const allModelOptions = Array.from(modelSelect.querySelectorAll('option'));

        brandSelect.addEventListener('change', function () {
            const brand = this.value;
            if (!brand) return;

            // Reset model dropdown
            modelSelect.innerHTML = '<option value="" disabled selected>Loading...</option>';

            fetch('/api/brand-models?brand=' + encodeURIComponent(brand))
                .then(res => res.json())
                .then(models => {
                    modelSelect.innerHTML = '<option value="" disabled selected>Select Model</option>';
                    models.forEach(m => {
                        const opt = document.createElement('option');
                        opt.value = m;
                        opt.textContent = m;
                        modelSelect.appendChild(opt);
                    });
                })
                .catch(() => {
                    // Fallback: show all models
                    modelSelect.innerHTML = '';
                    allModelOptions.forEach(opt => {
                        modelSelect.appendChild(opt.cloneNode(true));
                    });
                });
        });
    }
});
