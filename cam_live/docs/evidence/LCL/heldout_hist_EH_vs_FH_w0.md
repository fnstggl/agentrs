# eval_EH vs eval_FH (world 0; 8 paired objectives; code 9e4270372 / 9e4270372)

| measure | eval_EH | eval_FH | difference [95 % CI], sign-flip p |
|---|---:|---:|---|
| objectives achieved | 0.625 | 0.000 | +0.625 [+0.250, +0.875], p 0.062 |
| discounted verified return | 0.431 | 0.173 | +0.258 [+0.192, +0.325], p 0.008 |
| final acceptance share | 0.812 | 0.438 | +0.375 [+0.188, +0.500], p 0.031 |
| chosen action is a progress action (all) | 0.355 | 0.156 | +0.198 [+0.090, +0.332], p 0.016 |
| ... ordinary decisions only | 0.355 | 0.156 | +0.198 [+0.090, +0.332], p 0.016 |
| incompatible installs | 1.375 | 1.625 | -0.250 [-1.500, +0.875], p 0.844 |
| dependency failures | 2.250 | 2.750 | -0.500 [-2.125, +1.500], p 0.719 |
| no-op repeats | 1.125 | 0.375 | +0.750 [+0.125, +1.375], p 0.156 |
| inspect actions | 3.000 | 8.250 | -5.250 [-7.500, -3.375], p 0.008 |

By block of objectives (mean per objective):

| objectives | return A / B | achieved A / B | ordinary progress A / B | authority (A) |
|---|---|---|---|---|
| 0-3 | 0.451 / 0.169 | 3 / 0 | 0.344 / 0.172 | alpha 4.000 |
| 4-7 | 0.411 / 0.177 | 2 / 0 | 0.365 / 0.141 | alpha 4.000 |

Per objective:

| # | feature | A: achieved, return, sequence | B: achieved, return, sequence |
|---|---|---|---|
| 0 | page caching | 1, 0.36, inspect:cache=info inspect:tls certificate=info inspect:search index=info install:tls certificate/self-signed=installed install:search index/meilisearch=incompatible install:search index/elasticsearch=installed install:cache/redis=incompatible inspect:database=info install:cache/memcached=installed  | 0, 0.19, inspect:cache=info inspect:tls certificate=info inspect:search index=info install:database/sqlite=dependency install:search index/meilisearch=incompatible install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:cache/in-memory=incompatible install:cache/red |
| 1 | https access | 0, 0.41, install:database/mysql=dependency install:web server/nginx=dependency install:tls certificate/self-signed=installed install:web server/nginx=dependency install:object storage/s3=dependency install:search index/elasticsearch=installed install:object storage/s3=incompatible install:object storage/mini | 0, 0.11, inspect:auth service=info inspect:object storage=info install:object storage/s3=dependency install:object storage/s3=dependency install:object storage/minio=dependency inspect:web server=info install:object storage/local-disk=dependency inspect:message queue=info install:object storage/s3=dependency |
| 2 | public website | 1, 0.42, inspect:web server=info inspect:database=info install:tls certificate/self-signed=installed install:object storage/minio=dependency install:search index/elasticsearch=installed install:object storage/minio=installed install:web server/apache=installed inspect:web server=info install:auth service/jwt | 0, 0.17, inspect:web server=info install:object storage/local-disk=dependency install:object storage/minio=dependency install:tls certificate/self-signed=installed install:object storage/minio=dependency install:object storage/minio=dependency install:object storage/minio=dependency install:search index/elas |
| 3 | order history | 1, 0.62, install:tls certificate/self-signed=installed install:search index/meilisearch=incompatible install:database/mysql=installed install:cache/memcached=dependency inspect:database=info install:search index/elasticsearch=installed install:auth service/jwt=incompatible inspect:cache=info install:message  | 0, 0.19, inspect:database=info inspect:cache=info inspect:message queue=info inspect:tls certificate=info inspect:search index=info inspect:auth service=info install:tls certificate/self-signed=installed inspect:object storage=info inspect:web server=info install:database/mysql=installed install:database/mys |
| 4 | page caching | 1, 0.69, install:cache/memcached=dependency install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:cache/memcached=installed install:database/mysql=installed | 0, 0.33, inspect:cache=info install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:cache/redis=incompatible install:cache/memcached=installed inspect:cache=info inspect:cache=info inspect:web server=info inspect:web server=info inspect:database=info inspect:search  |
| 5 | https access | 0, 0.36, inspect:web server=info inspect:web server=info install:database/mysql=dependency install:tls certificate/self-signed=installed install:database/mysql=installed install:auth service/jwt=incompatible install:search index/elasticsearch=installed install:object storage/minio=installed install:web serve | 0, 0.24, inspect:web server=info inspect:tls certificate=info inspect:search index=info inspect:object storage=info inspect:web server=info inspect:auth service=info inspect:web server=info install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:object storage/minio |
| 6 | public website | 0, 0.19, inspect:web server=info inspect:message queue=info inspect:tls certificate=info install:web server/nginx=dependency install:tls certificate/self-signed=installed install:object storage/s3=dependency install:search index/elasticsearch=installed install:object storage/minio=installed install:web serve | 0, 0.00, inspect:web server=info inspect:tls certificate=info inspect:web server=info inspect:web server=info inspect:web server=info install:web server/caddy=dependency install:web server/caddy=dependency inspect:web server=info install:web server/apache=dependency install:search index/opensearch=incompatib |
| 7 | order history | 1, 0.39, install:message queue/rabbitmq=dependency inspect:database=info inspect:message queue=info inspect:auth service=info install:message queue/rabbitmq=dependency install:tls certificate/self-signed=installed install:database/mysql=installed install:message queue/rabbitmq=dependency install:message queu | 0, 0.14, inspect:database=info inspect:message queue=info inspect:database=info inspect:object storage=info inspect:database=info inspect:search index=info inspect:cache=info inspect:cache=info inspect:auth service=info install:tls certificate/self-signed=installed install:database/sqlite=incompatible instal |
