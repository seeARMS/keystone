import type { Metadata, Viewport } from 'next';
import { GeistMono } from 'geist/font/mono';
import { GeistSans } from 'geist/font/sans';
import { Provider } from '@/components/provider';
import { DOCS_PATH, SITE, description } from '@/lib/shared';
import './global.css';

export const metadata: Metadata = {
  metadataBase: new URL(SITE),
  title: { default: 'Keystone Docs', template: '%s · Keystone Docs' },
  description,
  applicationName: 'Keystone',
  icons: {
    icon: { url: `${DOCS_PATH}/icon.svg`, type: 'image/svg+xml' },
    apple: `${DOCS_PATH}/apple-touch-icon.png`,
  },
  openGraph: {
    type: 'website',
    siteName: 'Keystone',
    images: [{ url: `${SITE}/og.png`, width: 1200, height: 630 }],
  },
  twitter: { card: 'summary_large_image' },
};

export const viewport: Viewport = {
  themeColor: [
    { media: '(prefers-color-scheme: light)', color: '#fafafa' },
    { media: '(prefers-color-scheme: dark)', color: '#0a0a0a' },
  ],
};

export default function Layout({ children }: LayoutProps<'/'>) {
  return (
    <html lang="en" className={`${GeistSans.variable} ${GeistMono.variable} font-sans`} suppressHydrationWarning>
      <body className="flex min-h-screen flex-col">
        <Provider>{children}</Provider>
      </body>
    </html>
  );
}
