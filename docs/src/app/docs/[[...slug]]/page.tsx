import type { ComponentProps } from 'react';
import art from '@/lib/release-art.json';
import { source } from '@/lib/source';
import {
  DocsBody,
  DocsDescription,
  DocsPage,
  DocsTitle,
  EditOnGitHub,
  MarkdownCopyButton,
  ViewOptionsPopover,
} from 'fumadocs-ui/layouts/docs/page';
import { notFound } from 'next/navigation';
import { PageAuthorFooter } from '@/components/branding';
import { getMDXComponents } from '@/components/mdx';
import type { Metadata } from 'next';
import { createRelativeLink } from 'fumadocs-ui/mdx';
import { buildPageSchema } from '@/lib/schema';
import { AUTHOR, SITE, contentPath, gitConfig, markdownUrl, repoUrl } from '@/lib/shared';

const illustrations = new Map(Object.entries(art));

function ReleaseParagraph({ latest, ...props }: ComponentProps<'p'> & { latest: string; 'data-release'?: string }) {
  const tag = props['data-release'];
  const image = tag && illustrations.get(tag);
  return (
    <>
      <p {...props} />
      {image && (
        <img
          className="release-art"
          src={`/docs/images/releases/${tag}.svg`}
          alt={image[1]}
          width={900}
          height={222}
          decoding="async"
          loading={latest === `#${tag}` ? 'eager' : 'lazy'}
        />
      )}
    </>
  );
}

export default async function Page(props: PageProps<'/docs/[[...slug]]'>) {
  const params = await props.params;
  const page = source.getPage(params.slug);
  if (!page) notFound();

  const { body: MDX, toc } = await page.data.load();
  const md = markdownUrl(page.url);
  const changelog = page.path === 'changelog.mdx';
  const Link = createRelativeLink(source, page);
  const latest = toc.find((item) => item.depth === 2)?.url ?? '';
  const file = contentPath(page.path);
  const schema = buildPageSchema({
    url: page.url,
    slugs: page.slugs,
    path: page.path,
    title: page.data.title,
    searchTitle: page.data.searchTitle,
    description: page.data.description,
    hasPage: (slugs) => Boolean(source.getPage(slugs)),
  });

  const actions = (
    <div className={changelog ? 'flex items-center gap-2' : 'flex flex-row flex-wrap items-center gap-2 border-b pb-6'}>
      <MarkdownCopyButton markdownUrl={md} />
      <ViewOptionsPopover
        markdownUrl={md}
        githubUrl={`${repoUrl}/blob/${gitConfig.branch}/${file}`}
        pageUrl={`${SITE}${page.url}/`}
      />
    </div>
  );

  return (
    <DocsPage toc={changelog ? toc.filter((item) => item.depth === 2) : toc} full={page.data.full}>
      <script
        type="application/ld+json"
        dangerouslySetInnerHTML={{ __html: JSON.stringify(schema).replace(/</g, '\\u003c') }}
      />
      {changelog ? (
        <div className="flex flex-wrap items-center justify-between gap-3 border-b pb-5">
          <DocsTitle id="changelog" className="mb-0">{page.data.title}</DocsTitle>
          {actions}
        </div>
      ) : (
        <>
          <DocsTitle>{page.data.title}</DocsTitle>
          <DocsDescription className="mb-0">{page.data.description}</DocsDescription>
          {actions}
        </>
      )}
      <DocsBody className={changelog ? 'changelog' : undefined}>
        <MDX
          components={getMDXComponents({
            a: changelog ? ({ href, children, ...props }) => {
              const username = href?.match(/^https:\/\/github\.com\/([\w-]+)$/)?.[1];
              if (!username || children !== `@${username}`) return <Link href={href} {...props}>{children}</Link>;
              return (
                <a href={href} className="contributor">
                  <img src={`https://github.com/${username}.png?size=48`} alt="" width={20} height={20}
                    loading="lazy" referrerPolicy="no-referrer" />
                  {children}
                </a>
              );
            } : Link,
            ...(changelog && { p: (props) => <ReleaseParagraph latest={latest} {...props} /> }),
          })}
        />
      </DocsBody>
      <PageAuthorFooter editLink={<EditOnGitHub href={`${repoUrl}/edit/${gitConfig.branch}/${file}`} />} />
    </DocsPage>
  );
}

export async function generateStaticParams() {
  return source.generateParams();
}

export async function generateMetadata(props: PageProps<'/docs/[[...slug]]'>): Promise<Metadata> {
  const params = await props.params;
  const page = source.getPage(params.slug);
  if (!page) notFound();

  const url = `${SITE}${page.url}/`;
  const { searchTitle, title, description } = page.data;
  return {
    title: searchTitle ? { absolute: searchTitle } : title,
    description,
    authors: [{ name: AUTHOR.name, url: AUTHOR.url }],
    alternates: {
      canonical: url,
      types: { 'text/markdown': `${SITE}${markdownUrl(page.url)}` },
    },
    openGraph: {
      type: 'website',
      siteName: 'Keystone',
      url,
      title: searchTitle ?? title,
      description,
      images: [{ url: `${SITE}/og.png`, width: 1200, height: 630 }],
    },
  };
}
