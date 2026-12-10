(function (root, factory) {
  const api = factory();
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
  root.CreditGuard = api;
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  function featureVector(input) {
    return [
      Math.log1p(input.limit),
      input.age,
      input.late,
      input.status === "nobill" ? 1 : 0,
      input.status === "paid" ? 1 : 0,
      input.status === "late1" ? 1 : 0,
      input.status === "late2" ? 1 : 0,
      input.status === "late3" ? 1 : 0,
    ];
  }

  function scoreAccount(model, input) {
    const values = featureVector(input);
    let z = model.intercept;
    const parts = [];
    for (let i = 0; i < values.length; i += 1) {
      const standardized = (values[i] - model.mean[i]) / model.scale[i];
      const contribution = model.coef[i] * standardized;
      z += contribution;
      parts.push({
        name: model.features[i],
        contribution: contribution,
        raw: values[i],
      });
    }
    const p = 1 / (1 + Math.exp(-z));
    return { p: p, parts: parts };
  }

  function lateBucket(n) {
    if (n <= 0) return "0";
    if (n === 1) return "1";
    if (n === 2) return "2";
    return "3+";
  }

  function cohortFor(cohorts, status, late) {
    return cohorts[status + "|" + lateBucket(late)] || null;
  }

  return {
    featureVector: featureVector,
    scoreAccount: scoreAccount,
    lateBucket: lateBucket,
    cohortFor: cohortFor,
  };
});
