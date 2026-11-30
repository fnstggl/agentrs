# eval_E vs eval_F (world 0; 8 paired objectives; code e66b87cbd / e66b87cbd)

| measure | eval_E | eval_F | difference [95 % CI], sign-flip p |
|---|---:|---:|---|
| objectives achieved | 0.625 | 0.000 | +0.625 [+0.250, +0.875], p 0.062 |
| discounted verified return | 0.344 | 0.152 | +0.192 [+0.069, +0.307], p 0.023 |
| final acceptance share | 0.750 | 0.438 | +0.312 [+0.000, +0.625], p 0.188 |
| chosen action is a progress action (all) | 0.268 | 0.172 | +0.097 [+0.038, +0.161], p 0.062 |
| ... ordinary decisions only | 0.268 | 0.172 | +0.097 [+0.038, +0.161], p 0.062 |
| incompatible installs | 3.375 | 4.375 | -1.000 [-1.875, -0.375], p 0.062 |
| dependency failures | 1.250 | 0.500 | +0.750 [+0.000, +1.625], p 0.250 |
| no-op repeats | 0.375 | 0.125 | +0.250 [-0.250, +0.750], p 0.625 |
| inspect actions | 4.625 | 7.875 | -3.250 [-5.125, -1.375], p 0.023 |

By block of objectives (mean per objective):

| objectives | return A / B | achieved A / B | ordinary progress A / B | authority (A) |
|---|---|---|---|---|
| 0-3 | 0.292 / 0.152 | 2 / 0 | 0.238 / 0.172 | alpha 4.000 |
| 4-7 | 0.396 / 0.151 | 3 / 0 | 0.299 / 0.172 | alpha 4.000 |

Per objective:

| # | feature | A: achieved, return, sequence | B: achieved, return, sequence |
|---|---|---|---|
| 0 | page caching | 1, 0.48, install:database/mysql=dependency install:auth service/jwt=dependency install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed install:database/mysql=installed install:cache/in-memory=dependency install:search index/meilisearch=incompatible install:search index/ | 0, 0.17, inspect:cache=info inspect:tls certificate=info inspect:search index=info install:database/sqlite=dependency install:search index/meilisearch=incompatible install:search index/opensearch=incompatible install:search index/elasticsearch=installed install:tls certificate/letsencrypt=incompatible instal |
| 1 | https access | 0, 0.33, inspect:database=info inspect:object storage=info inspect:cache=info inspect:tls certificate=info install:tls certificate/self-signed=installed inspect:search index=info inspect:web server=info install:search index/meilisearch=incompatible install:search index/elasticsearch=installed install:object  | 0, 0.19, inspect:web server=info inspect:database=info inspect:tls certificate=info inspect:cache=info inspect:message queue=info inspect:auth service=info inspect:search index=info inspect:message queue=info inspect:object storage=info install:tls certificate/self-signed=installed install:search index/elast |
| 2 | public website | 0, 0.00, inspect:database=info inspect:web server=info inspect:cache=info inspect:tls certificate=info inspect:message queue=info inspect:auth service=info inspect:search index=info install:tls certificate/self-signed=installed install:tls certificate/self-signed=noop inspect:object storage=info install:sear | 0, 0.11, install:auth service/oauth=dependency inspect:database=info inspect:tls certificate=info inspect:web server=info inspect:cache=info inspect:object storage=info inspect:message queue=info inspect:search index=info install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=in |
| 3 | order history | 1, 0.36, inspect:search index=info inspect:database=info inspect:cache=info inspect:message queue=info inspect:auth service=info inspect:web server=info install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:database/mysql=installed install:cache/redis=incompatible | 0, 0.13, inspect:auth service=info inspect:database=info inspect:cache=info inspect:message queue=info inspect:tls certificate=info inspect:search index=info inspect:web server=info inspect:object storage=info install:tls certificate/letsencrypt=incompatible inspect:message queue=info install:tls certificate |
| 4 | page caching | 1, 0.58, install:database/mysql=dependency inspect:tls certificate=info install:tls certificate/self-signed=installed install:database/mysql=installed inspect:cache=info inspect:search index=info install:search index/elasticsearch=installed install:cache/redis=incompatible install:cache/memcached=installed | 0, 0.19, inspect:cache=info inspect:tls certificate=info inspect:database=info inspect:search index=info install:tls certificate/self-signed=installed install:search index/meilisearch=incompatible install:search index/opensearch=incompatible install:search index/elasticsearch=installed install:cache/redis=in |
| 5 | https access | 0, 0.33, inspect:tls certificate=info inspect:web server=info inspect:object storage=info inspect:message queue=info install:tls certificate/self-signed=installed install:search index/meilisearch=incompatible install:search index/elasticsearch=installed install:object storage/s3=incompatible install:object s | 0, 0.30, inspect:web server=info inspect:object storage=info inspect:tls certificate=info inspect:search index=info inspect:database=info install:tls certificate/self-signed=installed install:search index/meilisearch=incompatible install:search index/opensearch=incompatible install:search index/elasticsearch |
| 6 | public website | 1, 0.43, install:database/mysql=dependency install:auth service/oauth=dependency install:tls certificate/self-signed=installed install:database/mysql=installed install:auth service/ldap=installed install:cache/redis=dependency install:search index/meilisearch=incompatible install:search index/opensearch=inco | 0, 0.00, inspect:web server=info inspect:auth service=info inspect:database=info inspect:tls certificate=info inspect:object storage=info inspect:search index=info inspect:cache=info install:tls certificate/letsencrypt=incompatible install:search index/meilisearch=incompatible install:tls certificate/self-si |
| 7 | order history | 1, 0.24, inspect:cache=info inspect:auth service=info inspect:database=info inspect:message queue=info inspect:tls certificate=info install:tls certificate/self-signed=installed inspect:search index=info install:search index/meilisearch=incompatible install:search index/opensearch=incompatible install:search | 0, 0.11, inspect:web server=info inspect:database=info inspect:cache=info inspect:message queue=info inspect:auth service=info install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed inspect:search index=info install:search index/opensearch=incompatible install:search i |
