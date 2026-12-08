import { source } from '@/lib/source';
import { SITE } from '@/lib/shared';

export const revalidate = false;

export function GET() {
  const urls = source
    .getPages()
    .map((page) => `  <url><loc>${SITE}${page.url}/</loc></url>`)
    .join('\n');
  return new Response(
    `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${urls}\n</urlset>\n`,
    { headers: { 'content-type': 'application/xml; charset=utf-8' } },
  );
}
