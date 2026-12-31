'use client';

import { useLayoutEffect } from 'react';

// Next's client navigation can scroll to a hidden heading without opening its disclosure.
export function revealReleaseAnchor(hash: string) {
  if (!hash) return;
  const target = document.getElementById(hash.slice(1));
  const notes = target?.closest<HTMLDetailsElement>('.changelog details');
  if (!target || !notes) return;
  notes.open = true;
  target.scrollIntoView();
}

export function ReleaseAnchor() {
  useLayoutEffect(() => {
    const reveal = () => revealReleaseAnchor(location.hash);
    reveal();
    window.addEventListener('hashchange', reveal);
    window.addEventListener('popstate', reveal);
    return () => {
      window.removeEventListener('hashchange', reveal);
      window.removeEventListener('popstate', reveal);
    };
  }, []);
  return null;
}
