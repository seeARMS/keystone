'use client';
import {
  SearchDialog,
  SearchDialogClose,
  SearchDialogContent,
  SearchDialogHeader,
  SearchDialogIcon,
  SearchDialogInput,
  SearchDialogList,
  SearchDialogOverlay,
  type SharedProps,
} from 'fumadocs-ui/components/dialog/search';
import { useStaticSearch } from 'fumadocs-core/search/client';
import { revealReleaseAnchor } from '@/components/release-anchor';
import { DOCS_PATH } from '@/lib/shared';

/** Cmd+K search over the index built into the static export at /docs/api/search. */
export default function DefaultSearchDialog(props: SharedProps) {
  const search = useStaticSearch({ from: `${DOCS_PATH}/api/search` });

  return (
    <SearchDialog
      {...search}
      {...props}
      onSelect={(item) => {
        if (item.type === 'action' || !item.url.startsWith(`${DOCS_PATH}/changelog`)) return;
        revealReleaseAnchor(new URL(item.url, location.origin).hash);
      }}
    >
      <SearchDialogOverlay />
      <SearchDialogContent>
        <SearchDialogHeader>
          <SearchDialogIcon />
          <SearchDialogInput />
          <SearchDialogClose />
        </SearchDialogHeader>
        <SearchDialogList />
      </SearchDialogContent>
    </SearchDialog>
  );
}
