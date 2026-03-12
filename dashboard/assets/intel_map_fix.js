(() => {
  const triggerResize = () => {
    window.dispatchEvent(new Event("resize"));
  };

  const onHash = () => {
    if (window.location.hash === "#intel") {
      setTimeout(triggerResize, 200);
      setTimeout(triggerResize, 600);
    }
  };

  window.addEventListener("hashchange", onHash);
  window.addEventListener("load", onHash);
})();
