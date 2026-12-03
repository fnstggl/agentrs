# eval_E4 vs eval_F (world 0; 8 paired objectives; code e66b87cbd / e66b87cbd)

| measure | eval_E4 | eval_F | difference [95 % CI], sign-flip p |
|---|---:|---:|---|
| objectives achieved | 0.625 | 0.000 | +0.625 [+0.250, +0.875], p 0.062 |
| discounted verified return | 0.403 | 0.152 | +0.251 [+0.121, +0.368], p 0.023 |
| final acceptance share | 0.812 | 0.438 | +0.375 [+0.188, +0.625], p 0.062 |
| chosen action is a progress action (all) | 0.367 | 0.172 | +0.195 [+0.096, +0.299], p 0.031 |
| ... ordinary decisions only | 0.367 | 0.172 | +0.195 [+0.096, +0.299], p 0.031 |
| incompatible installs | 1.625 | 4.375 | -2.750 [-3.750, -1.625], p 0.016 |
| dependency failures | 1.000 | 0.500 | +0.500 [-0.375, +1.250], p 0.438 |
| no-op repeats | 0.375 | 0.125 | +0.250 [-0.250, +0.875], p 0.750 |
| inspect actions | 3.500 | 7.875 | -4.375 [-5.875, -2.875], p 0.008 |

By block of objectives (mean per objective):

| objectives | return A / B | achieved A / B | ordinary progress A / B | authority (A) |
|---|---|---|---|---|
| 0-3 | 0.401 / 0.152 | 2 / 0 | 0.387 / 0.172 | alpha 4.000 |
| 4-7 | 0.405 / 0.151 | 3 / 0 | 0.347 / 0.172 | alpha 4.000 |

Per objective:

| # | feature | A: achieved, return, sequence | B: achieved, return, sequence |
|---|---|---|---|
| 0 | page caching | 1, 0.51, inspect:cache=info install:tls certificate/self-signed=installed install:message queue/rabbitmq=dependency install:search index/elasticsearch=installed install:cache/redis=incompatible install:cache/memcached=installed install:cache/memcached=noop install:message queue/rabbitmq=installed install:dat | 0, 0.17, inspect:cache=info inspect:tls certificate=info inspect:search index=info install:database/sqlite=dependency install:search index/meilisearch=incompatible install:search index/opensearch=incompatible install:search index/elasticsearch=installed install:tls certificate/letsencrypt=incompatible instal |
| 1 | https access | 0, 0.33, inspect:tls certificate=info inspect:database=info inspect:cache=info inspect:search index=info install:tls certificate/self-signed=installed install:database/mysql=installed install:cache/memcached=dependency install:search index/elasticsearch=installed install:cache/memcached=installed install:aut | 0, 0.19, inspect:web server=info inspect:database=info inspect:tls certificate=info inspect:cache=info inspect:message queue=info inspect:auth service=info inspect:search index=info inspect:message queue=info inspect:object storage=info install:tls certificate/self-signed=installed install:search index/elast |
| 2 | public website | 0, 0.14, inspect:database=info inspect:object storage=info install:tls certificate/self-signed=installed inspect:cache=info inspect:search index=info install:search index/elasticsearch=installed install:cache/redis=incompatible install:cache/memcached=installed install:database/mysql=installed install:object | 0, 0.11, install:auth service/oauth=dependency inspect:database=info inspect:tls certificate=info inspect:web server=info inspect:cache=info inspect:object storage=info inspect:message queue=info inspect:search index=info install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=in |
| 3 | order history | 1, 0.62, inspect:search index=info install:search index/elasticsearch=installed install:database/mysql=dependency install:tls certificate/self-signed=installed install:database/mysql=installed install:message queue/rabbitmq=installed | 0, 0.13, inspect:auth service=info inspect:database=info inspect:cache=info inspect:message queue=info inspect:tls certificate=info inspect:search index=info inspect:web server=info inspect:object storage=info install:tls certificate/letsencrypt=incompatible inspect:message queue=info install:tls certificate |
| 4 | page caching | 1, 0.60, inspect:database=info install:database/mysql=dependency install:tls certificate/self-signed=installed install:database/mysql=installed inspect:cache=info install:search index/elasticsearch=installed install:cache/redis=incompatible install:cache/memcached=installed | 0, 0.19, inspect:cache=info inspect:tls certificate=info inspect:database=info inspect:search index=info install:tls certificate/self-signed=installed install:search index/meilisearch=incompatible install:search index/opensearch=incompatible install:search index/elasticsearch=installed install:cache/redis=in |
| 5 | https access | 0, 0.24, inspect:auth service=info inspect:database=info inspect:tls certificate=info inspect:web server=info inspect:cache=info inspect:object storage=info inspect:search index=info install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:cache/redis=incompatible in | 0, 0.30, inspect:web server=info inspect:object storage=info inspect:tls certificate=info inspect:search index=info inspect:database=info install:tls certificate/self-signed=installed install:search index/meilisearch=incompatible install:search index/opensearch=incompatible install:search index/elasticsearch |
| 6 | public website | 1, 0.31, inspect:tls certificate=info inspect:database=info inspect:cache=info install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:object storage/minio=installed install:message queue/rabbitmq=installed install:auth service/ldap=dependency install:database/mysql | 0, 0.00, inspect:web server=info inspect:auth service=info inspect:database=info inspect:tls certificate=info inspect:object storage=info inspect:search index=info inspect:cache=info install:tls certificate/letsencrypt=incompatible install:search index/meilisearch=incompatible install:tls certificate/self-si |
| 7 | order history | 1, 0.47, inspect:auth service=info inspect:cache=info install:database/mysql=dependency inspect:database=info install:tls certificate/self-signed=installed install:database/mysql=installed install:auth service/ldap=installed install:message queue/rabbitmq=dependency inspect:search index=info install:search i | 0, 0.11, inspect:web server=info inspect:database=info inspect:cache=info inspect:message queue=info inspect:auth service=info install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed inspect:search index=info install:search index/opensearch=incompatible install:search i |
