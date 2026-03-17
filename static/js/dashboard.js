/**
 * dashboard.js — Premium dark-theme Chart.js charts
 */

const GOLD = '#c8a84e';
const GOLD_DIM = 'rgba(200, 168, 78, 0.6)';
const PALETTE = ['#c8a84e', '#e5e5e5', '#737373', '#a3a3a3', '#d4d4d4', '#525252', '#fafafa', '#404040'];
const PALETTE_DIM = PALETTE.map(c => c + 'aa');

// Global dark defaults
Chart.defaults.color = '#525252';
Chart.defaults.borderColor = 'rgba(255, 255, 255, 0.04)';
Chart.defaults.font.family = "'Barlow Condensed', sans-serif";
Chart.defaults.font.weight = 500;
Chart.defaults.font.size = 12;

const tooltipStyle = {
    backgroundColor: '#1a1a1a',
    borderColor: 'rgba(255, 255, 255, 0.08)',
    borderWidth: 1,
    titleFont: { family: "'Barlow Condensed', sans-serif", size: 11, weight: 600 },
    bodyFont: { family: "'DM Sans', sans-serif", size: 13 },
    cornerRadius: 8,
    padding: 12,
    displayColors: true,
    boxPadding: 4
};

function formatINR(value) {
    return '\u20b9' + Math.round(value).toLocaleString('en-IN');
}

fetch('/api/metadata')
    .then(res => res.json())
    .then(data => {

        // ── Feature Importance (Horizontal Bar) ─────────────────
        const fiLabels = Object.keys(data.feature_importance);
        const fiValues = Object.values(data.feature_importance);

        new Chart(document.getElementById('featureChart'), {
            type: 'bar',
            data: {
                labels: fiLabels,
                datasets: [{
                    label: 'Importance',
                    data: fiValues,
                    backgroundColor: fiLabels.map((_, i) => i === 0 ? GOLD : 'rgba(255,255,255,0.08)'),
                    borderRadius: 4,
                    borderSkipped: false,
                    barThickness: 16
                }]
            },
            options: {
                indexAxis: 'y',
                responsive: true,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        ...tooltipStyle,
                        callbacks: { label: ctx => ' ' + (ctx.raw * 100).toFixed(1) + '%' }
                    }
                },
                scales: {
                    x: {
                        grid: { color: 'rgba(255,255,255,0.03)' },
                        ticks: { callback: v => (v * 100).toFixed(0) + '%', color: '#404040', font: { size: 11 } }
                    },
                    y: {
                        grid: { display: false },
                        ticks: { color: '#737373', font: { size: 12 } }
                    }
                }
            }
        });

        // ── Avg Price by Fuel Type (Bar) ────────────────────────
        const fuelData = data.chart_data.avg_price_by_fuel_type;
        if (fuelData) {
            const keys = Object.keys(fuelData);
            new Chart(document.getElementById('fuelChart'), {
                type: 'bar',
                data: {
                    labels: keys,
                    datasets: [{
                        label: 'Avg Price',
                        data: Object.values(fuelData),
                        backgroundColor: keys.map((_, i) => i === 0 ? GOLD : 'rgba(255,255,255,0.06)'),
                        borderRadius: 4,
                        borderSkipped: false,
                        barThickness: 28
                    }]
                },
                options: {
                    responsive: true,
                    plugins: {
                        legend: { display: false },
                        tooltip: {
                            ...tooltipStyle,
                            callbacks: { label: ctx => ' ' + formatINR(ctx.raw) }
                        }
                    },
                    scales: {
                        y: {
                            grid: { color: 'rgba(255,255,255,0.03)' },
                            ticks: { callback: v => formatINR(v), color: '#404040', font: { size: 11 } }
                        },
                        x: {
                            grid: { display: false },
                            ticks: { color: '#737373' }
                        }
                    }
                }
            });
        }

        // ── Avg Price by Transmission (Doughnut) ────────────────
        const transData = data.chart_data.avg_price_by_transmission_type;
        if (transData) {
            new Chart(document.getElementById('transmissionChart'), {
                type: 'doughnut',
                data: {
                    labels: Object.keys(transData),
                    datasets: [{
                        data: Object.values(transData),
                        backgroundColor: [GOLD, 'rgba(255,255,255,0.08)'],
                        borderColor: '#111111',
                        borderWidth: 3,
                        hoverOffset: 6
                    }]
                },
                options: {
                    responsive: true,
                    cutout: '70%',
                    plugins: {
                        legend: {
                            position: 'bottom',
                            labels: {
                                padding: 20,
                                usePointStyle: true,
                                pointStyleWidth: 10,
                                color: '#737373',
                                font: { family: "'Barlow Condensed', sans-serif", size: 13, weight: 500 }
                            }
                        },
                        tooltip: {
                            ...tooltipStyle,
                            callbacks: { label: ctx => ' ' + ctx.label + ': ' + formatINR(ctx.raw) }
                        }
                    }
                }
            });
        }

        // ── Price vs Vehicle Age (Line) ─────────────────────────
        const ageData = data.chart_data.price_by_age;
        if (ageData) {
            const ageLabels = Object.keys(ageData).sort((a, b) => Number(a) - Number(b));
            const ageValues = ageLabels.map(k => ageData[k]);
            const ctx = document.getElementById('ageChart').getContext('2d');

            const gradient = ctx.createLinearGradient(0, 0, 0, 280);
            gradient.addColorStop(0, 'rgba(200, 168, 78, 0.15)');
            gradient.addColorStop(1, 'rgba(200, 168, 78, 0.0)');

            new Chart(ctx, {
                type: 'line',
                data: {
                    labels: ageLabels.map(a => a + ' yr'),
                    datasets: [{
                        label: 'Avg Selling Price',
                        data: ageValues,
                        borderColor: GOLD,
                        backgroundColor: gradient,
                        fill: true,
                        tension: 0.4,
                        pointRadius: 2,
                        pointBackgroundColor: GOLD,
                        pointBorderColor: '#111111',
                        pointBorderWidth: 2,
                        pointHoverRadius: 5,
                        pointHoverBackgroundColor: GOLD,
                        pointHoverBorderColor: '#fff',
                        borderWidth: 2
                    }]
                },
                options: {
                    responsive: true,
                    plugins: {
                        legend: { display: false },
                        tooltip: {
                            ...tooltipStyle,
                            callbacks: { label: ctx => ' ' + formatINR(ctx.raw) }
                        }
                    },
                    scales: {
                        y: {
                            grid: { color: 'rgba(255,255,255,0.03)' },
                            ticks: { callback: v => formatINR(v), color: '#404040', font: { size: 11 } }
                        },
                        x: {
                            grid: { color: 'rgba(255,255,255,0.03)' },
                            ticks: { color: '#404040', font: { size: 10 }, maxRotation: 0 }
                        }
                    }
                }
            });
        }

        // ── Model R² Comparison (Horizontal Bar) ────────────────
        const modelComp = data.model_comparison;
        if (modelComp && document.getElementById('modelR2Chart')) {
            const names = modelComp.map(m => m.name);
            const r2Vals = modelComp.map(m => m.r2);
            const bestIdx = r2Vals.indexOf(Math.max(...r2Vals));

            new Chart(document.getElementById('modelR2Chart'), {
                type: 'bar',
                data: {
                    labels: names,
                    datasets: [{
                        label: 'R² Score',
                        data: r2Vals,
                        backgroundColor: names.map((_, i) => i === bestIdx ? GOLD : 'rgba(255,255,255,0.08)'),
                        borderRadius: 4,
                        barThickness: 20
                    }]
                },
                options: {
                    indexAxis: 'y',
                    responsive: true,
                    plugins: {
                        legend: { display: false },
                        tooltip: { ...tooltipStyle, callbacks: { label: ctx => ' R\u00b2: ' + ctx.raw.toFixed(4) } }
                    },
                    scales: {
                        x: { grid: { color: 'rgba(255,255,255,0.03)' }, min: 0, max: 1,
                             ticks: { callback: v => (v * 100) + '%', color: '#404040' } },
                        y: { grid: { display: false }, ticks: { color: '#737373' } }
                    }
                }
            });
        }

        // ── SHAP Feature Importance (Horizontal Bar) ────────────
        const shapData = data.shap_importance;
        if (shapData && Object.keys(shapData).length > 0 && document.getElementById('shapChart')) {
            const sLabels = Object.keys(shapData);
            const sValues = Object.values(shapData);

            new Chart(document.getElementById('shapChart'), {
                type: 'bar',
                data: {
                    labels: sLabels,
                    datasets: [{
                        label: 'SHAP Importance',
                        data: sValues,
                        backgroundColor: sLabels.map((_, i) => i === 0 ? GOLD : 'rgba(255,255,255,0.08)'),
                        borderRadius: 4,
                        barThickness: 16
                    }]
                },
                options: {
                    indexAxis: 'y',
                    responsive: true,
                    plugins: {
                        legend: { display: false },
                        tooltip: { ...tooltipStyle, callbacks: { label: ctx => ' ' + (ctx.raw * 100).toFixed(1) + '%' } }
                    },
                    scales: {
                        x: { grid: { color: 'rgba(255,255,255,0.03)' },
                             ticks: { callback: v => (v * 100).toFixed(0) + '%', color: '#404040' } },
                        y: { grid: { display: false }, ticks: { color: '#737373' } }
                    }
                }
            });
        }

        // ── Avg Price by Brand (Horizontal Bar) ─────────────────
        const brandData = data.chart_data.avg_price_by_brand;
        if (brandData && document.getElementById('brandChart')) {
            const bLabels = Object.keys(brandData);
            const bValues = Object.values(brandData);

            new Chart(document.getElementById('brandChart'), {
                type: 'bar',
                data: {
                    labels: bLabels,
                    datasets: [{
                        label: 'Avg Price',
                        data: bValues,
                        backgroundColor: bLabels.map((_, i) => i < 3 ? GOLD : 'rgba(255,255,255,0.06)'),
                        borderRadius: 4,
                        barThickness: 16
                    }]
                },
                options: {
                    indexAxis: 'y',
                    responsive: true,
                    plugins: {
                        legend: { display: false },
                        tooltip: { ...tooltipStyle, callbacks: { label: ctx => ' ' + formatINR(ctx.raw) } }
                    },
                    scales: {
                        x: { grid: { color: 'rgba(255,255,255,0.03)' },
                             ticks: { callback: v => formatINR(v), color: '#404040' } },
                        y: { grid: { display: false }, ticks: { color: '#737373', font: { size: 11 } } }
                    }
                }
            });
        }

        // ── KM vs Price Scatter ─────────────────────────────────
        const kmData = data.chart_data.km_vs_price;
        if (kmData && document.getElementById('kmScatterChart')) {
            const scatterPoints = kmData.km.map((k, i) => ({ x: k, y: kmData.price[i] }));

            new Chart(document.getElementById('kmScatterChart'), {
                type: 'scatter',
                data: {
                    datasets: [{
                        label: 'Cars',
                        data: scatterPoints,
                        backgroundColor: GOLD_DIM,
                        pointRadius: 3,
                        pointHoverRadius: 5,
                    }]
                },
                options: {
                    responsive: true,
                    plugins: {
                        legend: { display: false },
                        tooltip: {
                            ...tooltipStyle,
                            callbacks: {
                                label: ctx => ctx.raw.x.toLocaleString() + ' km \u2192 ' + formatINR(ctx.raw.y)
                            }
                        }
                    },
                    scales: {
                        x: { grid: { color: 'rgba(255,255,255,0.03)' },
                             ticks: { callback: v => (v/1000) + 'k km', color: '#404040' },
                             title: { display: true, text: 'KM Driven', color: '#525252' } },
                        y: { grid: { color: 'rgba(255,255,255,0.03)' },
                             ticks: { callback: v => formatINR(v), color: '#404040' } }
                    }
                }
            });
        }

        // ── Price Distribution Histogram ────────────────────────
        const distData = data.chart_data.price_distribution;
        if (distData && document.getElementById('priceHistChart')) {
            new Chart(document.getElementById('priceHistChart'), {
                type: 'bar',
                data: {
                    labels: distData.labels,
                    datasets: [{
                        label: 'Count',
                        data: distData.counts,
                        backgroundColor: GOLD_DIM,
                        borderRadius: 4,
                    }]
                },
                options: {
                    responsive: true,
                    plugins: {
                        legend: { display: false },
                        tooltip: { ...tooltipStyle, callbacks: { label: ctx => ' ' + ctx.raw + ' cars' } }
                    },
                    scales: {
                        x: { grid: { display: false }, ticks: { color: '#404040', font: { size: 9 }, maxRotation: 45 } },
                        y: { grid: { color: 'rgba(255,255,255,0.03)' }, ticks: { color: '#404040' } }
                    }
                }
            });
        }

        // ── Seller Type Breakdown (Doughnut) ────────────────────
        const sellerData = data.chart_data.seller_type_breakdown;
        if (sellerData && document.getElementById('sellerPieChart')) {
            new Chart(document.getElementById('sellerPieChart'), {
                type: 'doughnut',
                data: {
                    labels: Object.keys(sellerData),
                    datasets: [{
                        data: Object.values(sellerData),
                        backgroundColor: [GOLD, 'rgba(255,255,255,0.08)', 'rgba(255,255,255,0.16)'],
                        borderColor: '#111111',
                        borderWidth: 3,
                    }]
                },
                options: {
                    responsive: true,
                    cutout: '70%',
                    plugins: {
                        legend: {
                            position: 'bottom',
                            labels: { padding: 20, usePointStyle: true, color: '#737373',
                                      font: { family: "'Barlow Condensed', sans-serif", size: 13 } }
                        },
                        tooltip: { ...tooltipStyle, callbacks: { label: ctx => ' ' + ctx.label + ': ' + ctx.raw + ' cars' } }
                    }
                }
            });
        }

    })
    .catch(err => console.error('Failed to load dashboard data:', err));
