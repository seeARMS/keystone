-- Bootstrap the UniFi Protect 7.3+ Find Anything vector database (isSearchHost).
-- Protect rotates the login password on adoption via changeUserPassword.
SELECT 'CREATE ROLE "unifi-protect" WITH LOGIN'
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'unifi-protect')
\gexec

SELECT 'CREATE DATABASE "unifi-protect" OWNER "unifi-protect" ENCODING ''UTF8'''
WHERE NOT EXISTS (SELECT 1 FROM pg_database WHERE datname = 'unifi-protect')
\gexec

\connect "unifi-protect"
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS intarray;
