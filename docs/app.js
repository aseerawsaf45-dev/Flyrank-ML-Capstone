// App.js — Interactive Client Logic for FlyRank Research Paper

document.addEventListener('DOMContentLoaded', () => {
  const data = window.RESEARCH_DATA || { rankings: [], model_comparison: [] };

  // 1. Render Model Comparison Table
  const compTbody = document.getElementById('comparison-tbody');
  if (compTbody && data.model_comparison) {
    compTbody.innerHTML = data.model_comparison.map(m => {
      const isWinner = m.Model.includes('HistGradientBoosting');
      const highlightClass = isWinner ? 'style="font-weight: 700; background-color: #f5f3ff;"' : '';
      return `
        <tr ${highlightClass}>
          <td>${m.Model} ${isWinner ? '<span class="badge badge-accent">Selected</span>' : ''}</td>
          <td>${Number(m['ROC-AUC']).toFixed(4)}</td>
          <td>${Number(m['PR-AUC']).toFixed(4)}</td>
          <td>${(Number(m['Precision@50']) * 100).toFixed(1)}%</td>
          <td>${m['Lift@50']}x</td>
          <td>${(Number(m['Precision@100']) * 100).toFixed(1)}%</td>
          <td>${m['Lift@100']}x</td>
          <td>${Number(m['NDCG@50']).toFixed(4)}</td>
        </tr>
      `;
    }).join('');
  }

  // 2. Interactive Recommendations Table & Filter Engine
  let currentPage = 1;
  const pageSize = 15;
  const actionFilter = document.getElementById('filter-action');
  const searchFilter = document.getElementById('filter-search');
  const scoreFilter = document.getElementById('filter-score');
  const scoreValDisplay = document.getElementById('score-val');
  const recTbody = document.getElementById('recommendations-tbody');
  const paginationControls = document.getElementById('pagination-controls');

  function getBadgeClass(action) {
    switch (action) {
      case 'REFRESH': return 'badge-danger';
      case 'INVESTIGATE': return 'badge-warning';
      case 'IMPROVE': return 'badge-primary';
      case 'PROTECT': return 'badge-success';
      default: return 'badge-neutral';
    }
  }

  function renderRecommendations() {
    if (!recTbody || !data.rankings) return;

    const actionVal = actionFilter ? actionFilter.value : 'ALL';
    const searchVal = searchFilter ? searchFilter.value.toLowerCase().trim() : '';
    const minScore = scoreFilter ? parseFloat(scoreFilter.value) : 0;

    if (scoreValDisplay && scoreFilter) {
      scoreValDisplay.textContent = scoreFilter.value;
    }

    const filtered = data.rankings.filter(item => {
      if (actionVal !== 'ALL' && item.action !== actionVal) return false;
      if (item.opportunity_score < minScore) return false;
      if (searchVal) {
        const matchesCode = item.reason_codes.toLowerCase().includes(searchVal);
        const matchesEvidence = item.supporting_evidence.toLowerCase().includes(searchVal);
        const matchesId = item.anonymized_page_id.toLowerCase().includes(searchVal);
        if (!matchesCode && !matchesEvidence && !matchesId) return false;
      }
      return true;
    });

    const totalPages = Math.ceil(filtered.length / pageSize) || 1;
    if (currentPage > totalPages) currentPage = 1;

    const start = (currentPage - 1) * pageSize;
    const paginated = filtered.slice(start, start + pageSize);

    if (paginated.length === 0) {
      recTbody.innerHTML = `<tr><td colspan="8" style="text-align: center; color: var(--text-muted); padding: 2rem;">No matching candidate pages found for the selected criteria.</td></tr>`;
    } else {
      recTbody.innerHTML = paginated.map(row => `
        <tr>
          <td><code>${row.anonymized_page_id}</code></td>
          <td><strong style="color: #6366f1;">${Number(row.opportunity_score).toFixed(1)}</strong></td>
          <td><span class="badge ${getBadgeClass(row.action)}">${row.action}</span></td>
          <td><span style="font-size: 0.8rem; color: #475569;">${row.reason_codes}</span></td>
          <td>${Number(row.impressions_90d).toLocaleString()}</td>
          <td>${Number(row.ctr).toFixed(2)}%</td>
          <td>${row.avg_position > 0 ? Number(row.avg_position).toFixed(1) : '—'}</td>
          <td style="font-size: 0.82rem; color: #475569; max-width: 300px;">${row.supporting_evidence}</td>
        </tr>
      `).join('');
    }

    // Render Pagination Controls
    if (paginationControls) {
      paginationControls.innerHTML = `
        <button class="page-btn" ${currentPage === 1 ? 'disabled' : ''} id="prev-page">Previous</button>
        <span style="align-self: center; font-size: 0.85rem; color: var(--text-muted);">Page ${currentPage} of ${totalPages} (${filtered.length} pages)</span>
        <button class="page-btn" ${currentPage === totalPages ? 'disabled' : ''} id="next-page">Next</button>
      `;

      const prevBtn = document.getElementById('prev-page');
      const nextBtn = document.getElementById('next-page');

      if (prevBtn) prevBtn.addEventListener('click', () => { if (currentPage > 1) { currentPage--; renderRecommendations(); } });
      if (nextBtn) nextBtn.addEventListener('click', () => { if (currentPage < totalPages) { currentPage++; renderRecommendations(); } });
    }
  }

  if (actionFilter) actionFilter.addEventListener('change', () => { currentPage = 1; renderRecommendations(); });
  if (searchFilter) searchFilter.addEventListener('input', () => { currentPage = 1; renderRecommendations(); });
  if (scoreFilter) scoreFilter.addEventListener('input', () => { currentPage = 1; renderRecommendations(); });

  renderRecommendations();

  // 3. Image Modal Lightbox
  const modal = document.getElementById('image-modal');
  const modalImg = document.getElementById('modal-img');
  const modalCaption = document.getElementById('modal-caption');
  const modalClose = document.querySelector('.modal-close');

  document.querySelectorAll('.paper-img').forEach(img => {
    img.addEventListener('click', () => {
      if (modal && modalImg && modalCaption) {
        modal.style.display = 'block';
        modalImg.src = img.src;
        modalCaption.textContent = img.alt;
      }
    });
  });

  if (modalClose && modal) {
    modalClose.addEventListener('click', () => { modal.style.display = 'none'; });
    modal.addEventListener('click', (e) => { if (e.target === modal) modal.style.display = 'none'; });
  }

  // 4. Smooth Scroll & Active TOC Highlight
  const sections = document.querySelectorAll('.paper-section');
  const tocLinks = document.querySelectorAll('.toc-list a');

  window.addEventListener('scroll', () => {
    let current = '';
    sections.forEach(section => {
      const sectionTop = section.offsetTop - 100;
      if (window.pageYOffset >= sectionTop) {
        current = section.getAttribute('id');
      }
    });

    tocLinks.forEach(link => {
      link.classList.remove('active');
      if (link.getAttribute('href') === `#${current}`) {
        link.classList.add('active');
      }
    });
  });
});
