# eval_E4 vs eval_E (world 0; 8 paired objectives; code e66b87cbd / e66b87cbd)

| measure | eval_E4 | eval_E | difference [95 % CI], sign-flip p |
|---|---:|---:|---|
| objectives achieved | 0.625 | 0.625 | +0.000 [+0.000, +0.000], p 1.000 |
| discounted verified return | 0.403 | 0.344 | +0.059 [-0.029, +0.151], p 0.266 |
| final acceptance share | 0.812 | 0.750 | +0.062 [+0.000, +0.188], p 1.000 |
| chosen action is a progress action (all) | 0.367 | 0.268 | +0.099 [+0.036, +0.183], p 0.031 |
| ... ordinary decisions only | 0.367 | 0.268 | +0.099 [+0.036, +0.183], p 0.031 |
| incompatible installs | 1.625 | 3.375 | -1.750 [-3.000, -0.625], p 0.047 |
| dependency failures | 1.000 | 1.250 | -0.250 [-1.375, +0.750], p 0.844 |
| no-op repeats | 0.375 | 0.375 | +0.000 [-0.500, +0.625], p 1.000 |
| inspect actions | 3.500 | 4.625 | -1.125 [-2.875, +0.750], p 0.344 |

By block of objectives (mean per objective):

| objectives | return A / B | achieved A / B | ordinary progress A / B | authority (A) |
|---|---|---|---|---|
| 0-3 | 0.401 / 0.292 | 2 / 2 | 0.387 / 0.238 | alpha 4.000 |
| 4-7 | 0.405 / 0.396 | 3 / 3 | 0.347 / 0.299 | alpha 4.000 |

Per objective:

| # | feature | A: achieved, return, sequence | B: achieved, return, sequence |
|---|---|---|---|
| 0 | page caching | 1, 0.51, inspect:cache=info install:tls certificate/self-signed=installed install:message queue/rabbitmq=dependency install:search index/elasticsearch=installed install:cache/redis=incompatible install:cache/memcached=installed install:cache/memcached=noop install:message queue/rabbitmq=installed install:dat | 1, 0.48, install:database/mysql=dependency install:auth service/jwt=dependency install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed install:database/mysql=installed install:cache/in-memory=dependency install:search index/meilisearch=incompatible install:search index/ |
| 1 | https access | 0, 0.33, inspect:tls certificate=info inspect:database=info inspect:cache=info inspect:search index=info install:tls certificate/self-signed=installed install:database/mysql=installed install:cache/memcached=dependency install:search index/elasticsearch=installed install:cache/memcached=installed install:aut | 0, 0.33, inspect:database=info inspect:object storage=info inspect:cache=info inspect:tls certificate=info install:tls certificate/self-signed=installed inspect:search index=info inspect:web server=info install:search index/meilisearch=incompatible install:search index/elasticsearch=installed install:object  |
| 2 | public website | 0, 0.14, inspect:database=info inspect:object storage=info install:tls certificate/self-signed=installed inspect:cache=info inspect:search index=info install:search index/elasticsearch=installed install:cache/redis=incompatible install:cache/memcached=installed install:database/mysql=installed install:object | 0, 0.00, inspect:database=info inspect:web server=info inspect:cache=info inspect:tls certificate=info inspect:message queue=info inspect:auth service=info inspect:search index=info install:tls certificate/self-signed=installed install:tls certificate/self-signed=noop inspect:object storage=info install:sear |
| 3 | order history | 1, 0.62, inspect:search index=info install:search index/elasticsearch=installed install:database/mysql=dependency install:tls certificate/self-signed=installed install:database/mysql=installed install:message queue/rabbitmq=installed | 1, 0.36, inspect:search index=info inspect:database=info inspect:cache=info inspect:message queue=info inspect:auth service=info inspect:web server=info install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:database/mysql=installed install:cache/redis=incompatible |
| 4 | page caching | 1, 0.60, inspect:database=info install:database/mysql=dependency install:tls certificate/self-signed=installed install:database/mysql=installed inspect:cache=info install:search index/elasticsearch=installed install:cache/redis=incompatible install:cache/memcached=installed | 1, 0.58, install:database/mysql=dependency inspect:tls certificate=info install:tls certificate/self-signed=installed install:database/mysql=installed inspect:cache=info inspect:search index=info install:search index/elasticsearch=installed install:cache/redis=incompatible install:cache/memcached=installed |
| 5 | https access | 0, 0.24, inspect:auth service=info inspect:database=info inspect:tls certificate=info inspect:web server=info inspect:cache=info inspect:object storage=info inspect:search index=info install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:cache/redis=incompatible in | 0, 0.33, inspect:tls certificate=info inspect:web server=info inspect:object storage=info inspect:message queue=info install:tls certificate/self-signed=installed install:search index/meilisearch=incompatible install:search index/elasticsearch=installed install:object storage/s3=incompatible install:object s |
| 6 | public website | 1, 0.31, inspect:tls certificate=info inspect:database=info inspect:cache=info install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:object storage/minio=installed install:message queue/rabbitmq=installed install:auth service/ldap=dependency install:database/mysql | 1, 0.43, install:database/mysql=dependency install:auth service/oauth=dependency install:tls certificate/self-signed=installed install:database/mysql=installed install:auth service/ldap=installed install:cache/redis=dependency install:search index/meilisearch=incompatible install:search index/opensearch=inco |
| 7 | order history | 1, 0.47, inspect:auth service=info inspect:cache=info install:database/mysql=dependency inspect:database=info install:tls certificate/self-signed=installed install:database/mysql=installed install:auth service/ldap=installed install:message queue/rabbitmq=dependency inspect:search index=info install:search i | 1, 0.24, inspect:cache=info inspect:auth service=info inspect:database=info inspect:message queue=info inspect:tls certificate=info install:tls certificate/self-signed=installed inspect:search index=info install:search index/meilisearch=incompatible install:search index/opensearch=incompatible install:search |
