# eval_E1 vs eval_F (world 0; 8 paired objectives; code db24eaad9 / 6e1462ee8)

| measure | eval_E1 | eval_F | difference [95 % CI], sign-flip p |
|---|---:|---:|---|
| objectives achieved | 0.000 | 0.000 | +0.000 [+0.000, +0.000], p 1.000 |
| discounted verified return | 0.259 | 0.148 | +0.112 [-0.004, +0.220], p 0.125 |
| final acceptance share | 0.375 | 0.438 | -0.062 [-0.188, +0.000], p 1.000 |
| chosen action is a progress action (all) | 0.188 | 0.172 | +0.016 [+0.000, +0.039], p 0.500 |
| ... ordinary decisions only | 0.188 | 0.172 | +0.016 [+0.000, +0.039], p 0.500 |
| incompatible installs | 4.750 | 4.500 | +0.250 [-1.500, +2.000], p 0.906 |
| dependency failures | 1.250 | 0.375 | +0.875 [-0.375, +1.875], p 0.266 |
| no-op repeats | 4.875 | 0.125 | +4.750 [+2.750, +6.875], p 0.008 |
| inspect actions | 1.375 | 7.250 | -5.875 [-7.000, -4.625], p 0.008 |

By block of objectives (mean per objective):

| objectives | return A / B | achieved A / B | ordinary progress A / B | authority (A) |
|---|---|---|---|---|
| 0-3 | 0.263 / 0.158 | 0 / 0 | 0.188 / 0.172 | alpha 4.000 |
| 4-7 | 0.255 / 0.137 | 0 / 0 | 0.188 / 0.172 | alpha 4.000 |

Per objective:

| # | feature | A: achieved, return, sequence | B: achieved, return, sequence |
|---|---|---|---|
| 0 | page caching | 0, 0.10, inspect:cache=info install:tls certificate/self-signed=installed install:cache/in-memory=dependency install:search index/elasticsearch=installed install:cache/in-memory=incompatible install:cache/in-memory=incompatible install:cache/in-memory=incompatible install:cache/in-memory=incompatible install | 0, 0.17, inspect:cache=info inspect:object storage=info inspect:database=info inspect:search index=info inspect:tls certificate=info install:search index/elasticsearch=installed install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed install:cache/in-memory=incompatible |
| 1 | https access | 0, 0.50, install:tls certificate/self-signed=installed inspect:web server=info inspect:object storage=info install:tls certificate/letsencrypt=noop install:search index/meilisearch=incompatible install:search index/elasticsearch=installed install:object storage/s3=incompatible install:object storage/minio=in | 0, 0.17, inspect:web server=info inspect:message queue=info inspect:object storage=info inspect:database=info inspect:auth service=info inspect:tls certificate=info install:web server/apache=dependency install:auth service/ldap=dependency inspect:message queue=info install:tls certificate/managed=incompatibl |
| 2 | public website | 0, 0.00, install:tls certificate/self-signed=installed install:database/mysql=installed inspect:web server=info install:cache/in-memory=dependency install:cache/in-memory=dependency inspect:cache=info inspect:object storage=info install:cache/in-memory=dependency install:search index/elasticsearch=installed  | 0, 0.13, inspect:web server=info inspect:object storage=info inspect:search index=info inspect:tls certificate=info inspect:database=info inspect:auth service=info install:tls certificate/self-signed=installed install:search index/meilisearch=incompatible install:search index/opensearch=incompatible install: |
| 3 | order history | 0, 0.45, install:tls certificate/self-signed=installed install:database/mysql=installed install:tls certificate/managed=noop install:object storage/minio=dependency install:search index/meilisearch=incompatible install:search index/elasticsearch=installed install:object storage/local-disk=incompatible instal | 0, 0.16, inspect:database=info inspect:cache=info inspect:message queue=info inspect:auth service=info inspect:tls certificate=info inspect:search index=info inspect:web server=info inspect:object storage=info install:tls certificate/self-signed=installed install:database/sqlite=incompatible install:database |
| 4 | page caching | 0, 0.33, install:tls certificate/self-signed=installed install:tls certificate/managed=noop install:object storage/s3=dependency install:tls certificate/managed=noop install:database/mysql=installed inspect:cache=info install:search index/meilisearch=incompatible install:search index/elasticsearch=installed  | 0, 0.16, inspect:database=info inspect:auth service=info inspect:cache=info inspect:message queue=info inspect:tls certificate=info inspect:search index=info inspect:web server=info install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:cache/redis=incompatible ins |
| 5 | https access | 0, 0.50, install:tls certificate/self-signed=installed install:database/mysql=installed install:web server/caddy=dependency install:tls certificate/managed=noop install:object storage/s3=dependency install:search index/meilisearch=incompatible install:search index/elasticsearch=installed install:object stora | 0, 0.27, inspect:web server=info inspect:tls certificate=info inspect:object storage=info inspect:search index=info install:tls certificate/letsencrypt=incompatible install:search index/meilisearch=incompatible install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install |
| 6 | public website | 0, 0.00, install:tls certificate/self-signed=installed install:tls certificate/managed=noop install:object storage/s3=dependency install:database/mysql=installed install:tls certificate/letsencrypt=noop install:search index/elasticsearch=installed install:object storage/s3=incompatible install:tls certificat | 0, 0.00, inspect:web server=info inspect:database=info inspect:cache=info inspect:tls certificate=info inspect:search index=info inspect:message queue=info inspect:object storage=info inspect:auth service=info install:tls certificate/letsencrypt=incompatible install:search index/opensearch=incompatible insta |
| 7 | order history | 0, 0.19, install:tls certificate/managed=incompatible install:tls certificate/self-signed=installed install:tls certificate/self-signed=noop install:tls certificate/letsencrypt=noop install:tls certificate/letsencrypt=noop install:tls certificate/letsencrypt=noop install:tls certificate/letsencrypt=noop inst | 0, 0.13, inspect:database=info inspect:tls certificate=info inspect:cache=info inspect:search index=info inspect:message queue=info inspect:auth service=info inspect:web server=info inspect:object storage=info install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed inst |
