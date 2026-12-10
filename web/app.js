(function () {
  const LOG_MIN = Math.log(10000);
  const LOG_MAX = Math.log(1000000);
  const LATE_STATUSES = ["late1", "late2", "late3"];
  const PRESETS = [
    { id: "current", label: "Current", note: "Revolving, nothing late", limit: 140000, age: 34, status: "revolving", late: 0 },
    { id: "paid", label: "Paid in full", note: "Last cycle cleared", limit: 180000, age: 36, status: "paid", late: 0 },
    { id: "slip", label: "One slip", note: "A single late month", limit: 80000, age: 29, status: "late1", late: 1 },
    { id: "behind", label: "Falling behind", note: "Two months late, several misses", limit: 50000, age: 32, status: "late2", late: 4 },
  ];
  const PHRASES = {
    log_limit: ["Limit is lower than a typical account", "Limit is higher than a typical account"],
    age: ["Older than a typical account", "Younger than a typical account"],
    late_months: ["More late months than a typical account", "Fewer late months than a typical account"],
    st_nobill: ["Latest cycle has no balance", null],
    st_paid: ["Latest cycle was paid in full", null],
    st_late1: ["Latest cycle is one month late", null],
    st_late2: ["Latest cycle is two months late", null],
    st_late3: ["Latest cycle is three or more months late", null],
  };
  const STATUS_WORDS = {
    revolving: "revolving and current",
    nobill: "carrying no balance",
    paid: "paid in full last cycle",
    late1: "one month late",
    late2: "two months late",
    late3: "three or more months late",
  };

  const state = { limit: 140000, age: 34, status: "revolving", late: 0 };
  let book = null;

  const els = {
    form: document.getElementById("form"),
    presets: document.getElementById("presets"),
    limit: document.getElementById("limit"),
    age: document.getElementById("age"),
    limitValue: document.getElementById("limit-value"),
    ageValue: document.getElementById("age-value"),
    lateHint: document.getElementById("late-hint"),
    pct: document.getElementById("pct"),
    band: document.getElementById("band"),
    copy: document.getElementById("score-copy"),
    meter: document.getElementById("meter"),
    fill: document.getElementById("meter-fill"),
    bookTick: document.getElementById("meter-book"),
    meterCaption: document.getElementById("meter-caption"),
    cohort: document.getElementById("cohort"),
    why: document.getElementById("why"),
    livebar: document.getElementById("livebar"),
    liveBand: document.getElementById("livebar-band"),
    livePct: document.getElementById("livebar-pct"),
    charts: document.getElementById("charts"),
    method: document.getElementById("method-copy"),
    weights: document.getElementById("weights"),
    factAccounts: document.getElementById("fact-accounts"),
    factRate: document.getElementById("fact-rate"),
    factAuc: document.getElementById("fact-auc"),
    ageHelp: document.getElementById("age-help"),
  };

  function formatInt(n) {
    return Math.round(n).toLocaleString("en-US");
  }

  function formatPct(rate, digits) {
    return (rate * 100).toFixed(digits == null ? 1 : digits) + "%";
  }

  function limitFromSlider(value) {
    const raw = Math.exp(LOG_MIN + (Number(value) / 1000) * (LOG_MAX - LOG_MIN));
    return Math.min(1000000, Math.max(10000, Math.round(raw / 1000) * 1000));
  }

  function sliderFromLimit(limit) {
    const clamped = Math.min(1000000, Math.max(10000, limit));
    return Math.round(((Math.log(clamped) - LOG_MIN) / (LOG_MAX - LOG_MIN)) * 1000);
  }

  function bandFor(p) {
    if (p < 0.12) return { key: "quiet", label: "Quiet" };
    if (p < 0.22) return { key: "near", label: "Near the book" };
    if (p < 0.40) return { key: "elevated", label: "Elevated" };
    return { key: "high", label: "High" };
  }

  function buildPresets() {
    PRESETS.forEach(function (preset) {
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.preset = preset.id;
      const strong = document.createElement("strong");
      strong.textContent = preset.label;
      const small = document.createElement("small");
      small.textContent = preset.note;
      button.append(strong, small);
      button.addEventListener("click", function () {
        state.limit = preset.limit;
        state.age = preset.age;
        state.status = preset.status;
        state.late = preset.late;
        syncControls();
        render();
      });
      els.presets.appendChild(button);
    });
  }

  function syncControls() {
    els.limit.value = String(sliderFromLimit(state.limit));
    els.age.value = String(state.age);
    els.limitValue.textContent = formatInt(state.limit);
    els.ageValue.textContent = String(state.age);
    const status = els.form.querySelector('input[name="status"][value="' + state.status + '"]');
    const late = els.form.querySelector('input[name="late"][value="' + state.late + '"]');
    if (status) status.checked = true;
    if (late) late.checked = true;
    els.limit.setAttribute("aria-valuetext", formatInt(state.limit));
    els.age.setAttribute("aria-valuetext", String(state.age));
    const match = PRESETS.find(function (preset) {
      return preset.limit === state.limit && preset.age === state.age && preset.status === state.status && preset.late === state.late;
    });
    els.presets.querySelectorAll("button").forEach(function (button) {
      button.classList.toggle("is-selected", match && button.dataset.preset === match.id);
    });
  }

  function reasons(parts) {
    const rows = [];
    parts.forEach(function (part) {
      const phrase = PHRASES[part.name];
      if (!phrase) return;
      const isStatus = part.name.indexOf("st_") === 0;
      if (isStatus && part.raw !== 1) return;
      if (!isStatus && Math.abs(part.contribution) < 0.08) return;
      const raises = part.contribution > 0;
      const text = raises ? phrase[0] : phrase[1];
      if (!text) return;
      rows.push({ raises: raises, text: text, magnitude: Math.abs(part.contribution) });
    });
    rows.sort(function (a, b) { return b.magnitude - a.magnitude; });
    return rows.slice(0, 3);
  }

  function render() {
    if (!book) return;
    const scored = window.CreditGuard.scoreAccount(book.model, state);
    const band = bandFor(scored.p);
    const bookRate = book.dataset.defaultRate;
    els.pct.textContent = formatPct(scored.p);
    els.band.textContent = band.label;
    els.band.className = "band " + band.key;
    els.liveBand.textContent = band.label;
    els.livePct.textContent = formatPct(scored.p);

    let relation = "above the book’s " + formatPct(bookRate) + " default rate";
    if (band.key === "quiet") relation = "under the book’s " + formatPct(bookRate) + " default rate";
    if (band.key === "near") relation = "close to the book’s " + formatPct(bookRate) + " default rate";
    els.copy.textContent = "This sits " + relation + ".";

    const width = Math.max(0, Math.min(100, scored.p * 100));
    els.fill.style.width = width + "%";
    els.meter.setAttribute("aria-label", "Scorecard " + formatPct(scored.p) + ". Book average " + formatPct(bookRate) + ".");

    const cohort = window.CreditGuard.cohortFor(book.cohorts, state.status, state.late);
    if (cohort && cohort.count >= 30) {
      const bucket = window.CreditGuard.lateBucket(state.late);
      const lateText = bucket === "0" ? "no late months" : bucket === "1" ? "1 late month" : bucket === "2" ? "2 late months" : "3 or more late months";
      els.cohort.textContent = "In the training set, " + formatInt(cohort.count) + " accounts were " + STATUS_WORDS[state.status] + " with " + lateText + ", and " + formatPct(cohort.rate) + " of them defaulted.";
    } else {
      els.cohort.textContent = "Too few training accounts share this exact pattern, so the figure above is the scorecard alone.";
    }

    els.why.replaceChildren();
    const lines = reasons(scored.parts);
    if (!lines.length) {
      const item = document.createElement("li");
      item.textContent = "This account sits close to a typical one on every input.";
      els.why.appendChild(item);
    } else {
      lines.forEach(function (line) {
        const item = document.createElement("li");
        const dir = document.createElement("span");
        dir.className = "dir " + (line.raises ? "up" : "down");
        dir.textContent = line.raises ? "Raises" : "Lowers";
        const text = document.createElement("span");
        text.textContent = line.text;
        item.append(dir, text);
        els.why.appendChild(item);
      });
    }
  }

  function clampLate() {
    if (state.status === "late3" && state.late < 2) state.late = 2;
    else if (LATE_STATUSES.indexOf(state.status) !== -1 && state.late < 1) state.late = 1;

    if (state.status === "late3" && state.late === 2) {
      els.lateHint.textContent = "In this file, a delay of three or more months comes with at least two late codes.";
    } else if (LATE_STATUSES.indexOf(state.status) !== -1 && state.late === 1) {
      els.lateHint.textContent = "The latest month is already late, so the count stays at least 1.";
    } else {
      els.lateHint.textContent = "How many of the six recorded months carry a late code. The latest month counts.";
    }
  }

  function readForm() {
    state.limit = limitFromSlider(els.limit.value);
    state.age = Number(els.age.value);
    const status = els.form.querySelector('input[name="status"]:checked');
    const late = els.form.querySelector('input[name="late"]:checked');
    if (status) state.status = status.value;
    if (late) state.late = Number(late.value);
    clampLate();
    syncControls();
    render();
  }

  function addChart(title, observation, rows) {
    const card = document.createElement("article");
    card.className = "chart";
    const heading = document.createElement("h3");
    heading.textContent = title;
    const note = document.createElement("p");
    note.className = "obs";
    note.textContent = observation;
    const list = document.createElement("div");
    list.className = "bars";
    const max = Math.max.apply(null, rows.map(function (row) { return row.rate; }));
    rows.forEach(function (row) {
      const line = document.createElement("div");
      line.className = "bar-row";
      line.setAttribute("role", "img");
      line.setAttribute("aria-label", row.label + ": " + formatPct(row.rate) + " of " + formatInt(row.count) + " accounts");
      const label = document.createElement("span");
      label.className = "bar-label";
      label.textContent = row.label;
      const track = document.createElement("span");
      track.className = "bar-track";
      const fill = document.createElement("span");
      fill.className = "bar-fill" + (row.rate >= 0.4 ? " is-high" : "");
      fill.style.width = Math.max(2, (row.rate / max) * 100) + "%";
      track.appendChild(fill);
      const value = document.createElement("span");
      value.className = "bar-value";
      value.textContent = formatPct(row.rate);
      line.append(label, track, value);
      list.appendChild(line);
    });
    card.append(heading, note, list);
    els.charts.appendChild(card);
  }

  function fillMethod() {
    const m = book.metrics;
    const d = book.dataset;
    const paragraphs = [
      "Logistic regression on the log of the credit limit, age, the latest repayment code, and how many of six months were late. Revolving-and-current is the baseline code, and each other code has its own weight.",
      "Fit on " + formatInt(m.trainAccounts) + " accounts and checked on " + formatInt(m.testAccounts) + " held out at random, stratified on default. " + formatInt(d.missingAges) + " missing ages were filled with the training median, " + Math.round(d.ageImputedWith) + ".",
      "Holdout ROC-AUC is " + m.auc.toFixed(2) + ". Brier score is " + m.brier.toFixed(3) + ". At a threshold of " + formatPct(m.threshold) + ", chosen to lift F2, recall is " + formatPct(m.recall, 0) + " and precision is " + formatPct(m.precision, 0) + ". That threshold flags " + formatPct(m.flagRate, 0) + " of holdout accounts, so this page shows the probability rather than a yes or no.",
      "The repository still trains a wider set of models under src/. This page is the scorecard anyone can try without installing Python.",
    ];
    paragraphs.forEach(function (text) {
      const p = document.createElement("p");
      p.textContent = text;
      els.method.appendChild(p);
    });

    const maxAbs = Math.max.apply(null, book.importance.map(function (item) { return Math.abs(item.coef); }));
    book.importance.forEach(function (item) {
      const line = document.createElement("div");
      line.className = "bar-row";
      const label = document.createElement("span");
      label.className = "bar-label";
      label.textContent = item.label;
      const track = document.createElement("span");
      track.className = "bar-track";
      const fill = document.createElement("span");
      fill.className = "bar-fill" + (item.coef < 0 ? "" : " is-high");
      fill.style.width = Math.max(4, (Math.abs(item.coef) / maxAbs) * 100) + "%";
      track.appendChild(fill);
      const value = document.createElement("span");
      value.className = "bar-value";
      value.textContent = (item.coef > 0 ? "+" : "") + item.coef.toFixed(2);
      line.append(label, track, value);
      els.weights.appendChild(line);
    });
  }

  function verifyChecks() {
    book.checks.forEach(function (check) {
      const scored = window.CreditGuard.scoreAccount(book.model, check);
      if (Math.abs(scored.p - check.p) > 0.002) {
        throw new Error("Scorecard check failed for " + check.name);
      }
    });
  }

  function paint() {
    els.factAccounts.textContent = formatInt(book.dataset.accounts);
    els.factRate.textContent = formatPct(book.dataset.defaultRate);
    els.factAuc.textContent = book.metrics.auc.toFixed(2);
    els.ageHelp.textContent = formatInt(book.dataset.missingAges) + " missing ages in the file were filled with the training median, " + Math.round(book.dataset.ageImputedWith) + ", before the fit.";
    const bookRate = book.dataset.defaultRate * 100;
    els.bookTick.style.left = bookRate + "%";
    els.meterCaption.textContent = "The mark on the bar is the book average, " + formatPct(book.dataset.defaultRate) + ".";
    book.charts.status.forEach(function (row) {
      const slot = document.querySelector('[data-rate="' + row.id + '"]');
      if (slot) slot.textContent = formatPct(row.rate);
    });
    addChart("Latest repayment", book.observations.status, book.charts.status);
    addChart("Credit utilization", book.observations.utilization, book.charts.utilization);
    addChart("Age", book.observations.age, book.charts.age);
    addChart("Education", book.observations.education, book.charts.education);
    fillMethod();
    syncControls();
    render();
  }

  buildPresets();
  els.form.addEventListener("input", readForm);
  els.form.addEventListener("change", readForm);

  const scoreCard = document.getElementById("score");
  if ("IntersectionObserver" in window) {
    const watcher = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        els.livebar.classList.toggle("is-hidden", entry.isIntersecting);
      });
    }, { threshold: 0.35 });
    watcher.observe(scoreCard);
  }

  fetch("model.json")
    .then(function (response) {
      if (!response.ok) throw new Error("model.json " + response.status);
      return response.json();
    })
    .then(function (data) {
      book = data;
      verifyChecks();
      paint();
    })
    .catch(function () {
      els.copy.textContent = "The scorecard file did not load. Refresh the page.";
      els.band.textContent = "Unavailable";
    });
})();
