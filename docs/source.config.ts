import { defineConfig } from 'fumadocs-mdx/config';
import { replaceSource } from 'fumadocs-core/mdx-plugins/stringifier';
import type { Element, ElementContent, Nodes, Root } from 'hast';
import type { Parent, Root as Markdown } from 'mdast';
import type { Plugin } from 'unified';

// Keep dots in version anchors. The default slugger conflates 1.2.34 and 1.23.4.
const versionAnchors: Plugin<[], Markdown> = function () {
  (this.data().headingHooks ??= []).push((heading, ctx) => {
    if (heading.type !== 'heading' || heading.depth !== 2 || heading.children.length !== 1) return;
    const [label] = heading.children;
    if (label?.type === 'text' && /^\d+\.\d+\.\d+$/.test(label.value)) {
      ctx.properties.id = `v${label.value}`;
      ctx.setText(label, `v${label.value}`);
    }
  });

  return (tree, file) => {
    if (file.basename !== 'changelog.mdx') return;
    // Assign section IDs before indexing and Markdown export. Numbered slugs like
    // "fixes-2" would move to another release each time we prepend an entry.
    let tag: string | undefined;
    function prepareChangelog(parent: Parent) {
      parent.children = parent.children.filter((node) => {
        if (node.type === 'heading' && node.data?.hProperties) {
          const props = node.data.hProperties;
          const label = node.children[0];
          if (node.depth === 2 && typeof props.id === 'string') tag = props.id;
          if (node.depth === 3 && tag && label?.type === 'text') {
            props.id = `${tag}-${label.value.toLowerCase()}`;
          }
        }
        // Editorial references belong in the source only.
        if (node.type === 'html' && node.value.startsWith('<!-- refs: ')) {
          replaceSource(file, node, '');
          return false;
        }
        if ('children' in node) prepareChangelog(node);
        return true;
      });
    }
    prepareChangelog(tree);
  };
};

function element(tagName: string, children: ElementContent[], properties: Element['properties'] = {}): Element {
  return { type: 'element', tagName, properties, children };
}

function release([heading, metadata, takeaway, ...body]: Element[]) {
  const tag = String(heading.properties.id);
  const [stamp, link] = metadata.children;
  const split = body.findIndex((node) => node.tagName === 'h3');
  if (stamp.type !== 'text' || link.type !== 'element' || link.tagName !== 'a' || split < 0)
    throw new Error(`Check the release date, link and sections for ${tag}`);

  const dateTime = stamp.value.slice(0, 10);
  const date = new Date(dateTime).toLocaleDateString('en-US', {
    month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC',
  });
  const changes = body.slice(split);
  const count = changes.reduce((n, node) =>
    n + node.children.filter((child) => child.type === 'element' && child.tagName === 'li').length, 0);
  const total = `${count} ${count === 1 ? 'commit' : 'commits'}`;
  const label = element('p', [
    { type: 'text', value: 'All changes' },
    element('span', [{ type: 'text', value: total }]),
  ], { className: ['changes-label'] });

  takeaway.properties['data-release'] = tag;
  return element('section', [
    element('header', [heading, element('time', [{ type: 'text', value: date }], { dateTime }), link]),
    takeaway,
    ...body.slice(0, split),
    element('div', [label, ...changes], { className: ['release-changes'] }),
  ], { ariaLabelledBy: [tag] });
}

// Group only the included changelog, after Fumadocs has indexed every original heading.
const releaseLayout: Plugin<[], Root> = () => (tree, file) => {
  if (file.basename !== 'changelog.mdx') return;
  const children: Nodes[] = tree.children;
  const included = children.find((node) => node.type === 'root');
  if (!included) throw new Error('Expected the Markdown changelog include');
  const entries: Element[][] = [];
  for (const node of included.children) {
    if (node.type !== 'element' || node.tagName === 'h1') continue;
    if (node.tagName === 'h2') entries.push([]);
    const entry = entries.at(-1);
    if (!entry) throw new Error('Expected a version heading first');
    entry.push(node);
  }
  included.children = entries.map(release);
};

export default defineConfig({
  mdxOptions: { remarkPlugins: [versionAnchors], rehypePlugins: [releaseLayout] },
});
