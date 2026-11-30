# eval_E vs eval_A (world 0; 8 paired objectives; code e66b87cbd / 54da77ace)

| measure | eval_E | eval_A | difference [95 % CI], sign-flip p |
|---|---:|---:|---|
| objectives achieved | 0.625 | 0.375 | +0.250 [+0.000, +0.625], p 0.500 |
| discounted verified return | 0.344 | 0.177 | +0.167 [+0.071, +0.275], p 0.031 |
| final acceptance share | 0.750 | 0.562 | +0.188 [+0.000, +0.438], p 0.500 |
| chosen action is a progress action (all) | 0.268 | 0.197 | +0.071 [+0.014, +0.141], p 0.125 |
| ... ordinary decisions only | 0.268 | 0.197 | +0.071 [+0.014, +0.141], p 0.125 |
| incompatible installs | 3.375 | 3.750 | -0.375 [-1.375, +0.625], p 0.688 |
| dependency failures | 1.250 | 0.125 | +1.125 [+0.250, +2.250], p 0.125 |
| no-op repeats | 0.375 | 0.000 | +0.375 [+0.125, +0.750], p 0.250 |
| inspect actions | 4.625 | 7.875 | -3.250 [-5.500, -1.250], p 0.016 |

By block of objectives (mean per objective):

| objectives | return A / B | achieved A / B | ordinary progress A / B | authority (A) |
|---|---|---|---|---|
| 0-3 | 0.292 / 0.179 | 2 / 2 | 0.238 / 0.207 | alpha 4.000 |
| 4-7 | 0.396 / 0.175 | 3 / 1 | 0.299 / 0.188 | alpha 4.000 |

Per objective:

| # | feature | A: achieved, return, sequence | B: achieved, return, sequence |
|---|---|---|---|
| 0 | page caching | 1, 0.48, install:database/mysql=dependency install:auth service/jwt=dependency install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed install:database/mysql=installed install:cache/in-memory=dependency install:search index/meilisearch=incompatible install:search index/ | 1, 0.26, inspect:database=info inspect:cache=info inspect:message queue=info inspect:auth service=info inspect:tls certificate=info inspect:search index=info inspect:web server=info inspect:object storage=info install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed inst |
| 1 | https access | 0, 0.33, inspect:database=info inspect:object storage=info inspect:cache=info inspect:tls certificate=info install:tls certificate/self-signed=installed inspect:search index=info inspect:web server=info install:search index/meilisearch=incompatible install:search index/elasticsearch=installed install:object  | 0, 0.22, inspect:tls certificate=info inspect:web server=info inspect:database=info inspect:cache=info inspect:message queue=info inspect:auth service=info inspect:search index=info inspect:object storage=info install:tls certificate/self-signed=installed install:search index/meilisearch=incompatible install |
| 2 | public website | 0, 0.00, inspect:database=info inspect:web server=info inspect:cache=info inspect:tls certificate=info inspect:message queue=info inspect:auth service=info inspect:search index=info install:tls certificate/self-signed=installed install:tls certificate/self-signed=noop inspect:object storage=info install:sear | 0, 0.00, inspect:database=info inspect:tls certificate=info inspect:cache=info inspect:message queue=info inspect:auth service=info inspect:search index=info inspect:web server=info inspect:object storage=info install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed inst |
| 3 | order history | 1, 0.36, inspect:search index=info inspect:database=info inspect:cache=info inspect:message queue=info inspect:auth service=info inspect:web server=info install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:database/mysql=installed install:cache/redis=incompatible | 1, 0.24, inspect:database=info inspect:cache=info inspect:message queue=info inspect:auth service=info inspect:tls certificate=info inspect:search index=info inspect:web server=info install:tls certificate/self-signed=installed install:search index/meilisearch=incompatible install:search index/opensearch=inc |
| 4 | page caching | 1, 0.58, install:database/mysql=dependency inspect:tls certificate=info install:tls certificate/self-signed=installed install:database/mysql=installed inspect:cache=info inspect:search index=info install:search index/elasticsearch=installed install:cache/redis=incompatible install:cache/memcached=installed | 0, 0.24, inspect:cache=info inspect:tls certificate=info inspect:search index=info install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:cache/redis=incompatible install:cache/memcached=installed inspect:cache=info  |
| 5 | https access | 0, 0.33, inspect:tls certificate=info inspect:web server=info inspect:object storage=info inspect:message queue=info install:tls certificate/self-signed=installed install:search index/meilisearch=incompatible install:search index/elasticsearch=installed install:object storage/s3=incompatible install:object s | 0, 0.22, inspect:database=info inspect:tls certificate=info inspect:cache=info inspect:web server=info inspect:search index=info inspect:object storage=info inspect:message queue=info inspect:auth service=info install:tls certificate/self-signed=installed install:search index/meilisearch=incompatible install |
| 6 | public website | 1, 0.43, install:database/mysql=dependency install:auth service/oauth=dependency install:tls certificate/self-signed=installed install:database/mysql=installed install:auth service/ldap=installed install:cache/redis=dependency install:search index/meilisearch=incompatible install:search index/opensearch=inco | 0, 0.00, inspect:database=info inspect:tls certificate=info inspect:cache=info inspect:message queue=info inspect:auth service=info inspect:search index=info inspect:web server=info inspect:object storage=info install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install: |
| 7 | order history | 1, 0.24, inspect:cache=info inspect:auth service=info inspect:database=info inspect:message queue=info inspect:tls certificate=info install:tls certificate/self-signed=installed inspect:search index=info install:search index/meilisearch=incompatible install:search index/opensearch=incompatible install:search | 1, 0.24, inspect:database=info inspect:cache=info inspect:message queue=info inspect:auth service=info inspect:tls certificate=info inspect:search index=info inspect:web server=info inspect:object storage=info install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed inst |
