# eval_EH vs eval_AH (world 0; 8 paired objectives; code 9e4270372 / 9e4270372)

| measure | eval_EH | eval_AH | difference [95 % CI], sign-flip p |
|---|---:|---:|---|
| objectives achieved | 0.625 | 0.375 | +0.250 [-0.250, +0.625], p 0.625 |
| discounted verified return | 0.431 | 0.236 | +0.195 [+0.066, +0.304], p 0.039 |
| final acceptance share | 0.812 | 0.688 | +0.125 [-0.125, +0.312], p 0.625 |
| chosen action is a progress action (all) | 0.355 | 0.225 | +0.130 [+0.002, +0.287], p 0.125 |
| ... ordinary decisions only | 0.355 | 0.225 | +0.130 [+0.002, +0.287], p 0.125 |
| incompatible installs | 1.375 | 1.875 | -0.500 [-1.375, +0.125], p 0.500 |
| dependency failures | 2.250 | 2.375 | -0.125 [-1.000, +1.000], p 1.000 |
| no-op repeats | 1.125 | 0.375 | +0.750 [-0.125, +1.625], p 0.250 |
| inspect actions | 3.000 | 6.625 | -3.625 [-5.500, -1.750], p 0.031 |

By block of objectives (mean per objective):

| objectives | return A / B | achieved A / B | ordinary progress A / B | authority (A) |
|---|---|---|---|---|
| 0-3 | 0.451 / 0.245 | 3 / 2 | 0.344 / 0.241 | alpha 4.000 |
| 4-7 | 0.411 / 0.228 | 2 / 1 | 0.365 / 0.209 | alpha 4.000 |

Per objective:

| # | feature | A: achieved, return, sequence | B: achieved, return, sequence |
|---|---|---|---|
| 0 | page caching | 1, 0.36, inspect:cache=info inspect:tls certificate=info inspect:search index=info install:tls certificate/self-signed=installed install:search index/meilisearch=incompatible install:search index/elasticsearch=installed install:cache/redis=incompatible inspect:database=info install:cache/memcached=installed  | 0, 0.22, inspect:cache=info inspect:tls certificate=info inspect:search index=info install:tls certificate/self-signed=installed install:search index/meilisearch=incompatible install:search index/opensearch=incompatible install:search index/elasticsearch=installed install:cache/redis=incompatible install:cac |
| 1 | https access | 0, 0.41, install:database/mysql=dependency install:web server/nginx=dependency install:tls certificate/self-signed=installed install:web server/nginx=dependency install:object storage/s3=dependency install:search index/elasticsearch=installed install:object storage/s3=incompatible install:object storage/mini | 0, 0.22, inspect:web server=info inspect:tls certificate=info inspect:object storage=info inspect:auth service=info install:web server/apache=dependency inspect:database=info inspect:search index=info install:database/sqlite=dependency install:tls certificate/self-signed=installed install:database/sqlite=inc |
| 2 | public website | 1, 0.42, inspect:web server=info inspect:database=info install:tls certificate/self-signed=installed install:object storage/minio=dependency install:search index/elasticsearch=installed install:object storage/minio=installed install:web server/apache=installed inspect:web server=info install:auth service/jwt | 1, 0.29, inspect:web server=info inspect:database=info inspect:web server=info inspect:object storage=info inspect:tls certificate=info inspect:auth service=info install:search index/elasticsearch=installed install:tls certificate/self-signed=installed install:web server/nginx=dependency install:object stora |
| 3 | order history | 1, 0.62, install:tls certificate/self-signed=installed install:search index/meilisearch=incompatible install:database/mysql=installed install:cache/memcached=dependency inspect:database=info install:search index/elasticsearch=installed install:auth service/jwt=incompatible inspect:cache=info install:message  | 1, 0.26, inspect:database=info inspect:cache=info inspect:message queue=info inspect:auth service=info inspect:tls certificate=info inspect:search index=info install:cache/redis=dependency install:cache/redis=dependency install:tls certificate/self-signed=installed install:cache/in-memory=dependency install: |
| 4 | page caching | 1, 0.69, install:cache/memcached=dependency install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:cache/memcached=installed install:database/mysql=installed | 0, 0.24, inspect:cache=info install:cache/redis=dependency inspect:cache=info install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:cache/redis=incompatible inspect:cache=info install:cache/memcached=installed inspect:cache=info install:cache/memcached=noop inspec |
| 5 | https access | 0, 0.36, inspect:web server=info inspect:web server=info install:database/mysql=dependency install:tls certificate/self-signed=installed install:database/mysql=installed install:auth service/jwt=incompatible install:search index/elasticsearch=installed install:object storage/minio=installed install:web serve | 0, 0.22, inspect:web server=info inspect:web server=info inspect:web server=info inspect:web server=info inspect:object storage=info inspect:tls certificate=info inspect:object storage=info install:object storage/minio=dependency install:tls certificate/self-signed=installed install:object storage/minio=depe |
| 6 | public website | 0, 0.19, inspect:web server=info inspect:message queue=info inspect:tls certificate=info install:web server/nginx=dependency install:tls certificate/self-signed=installed install:object storage/s3=dependency install:search index/elasticsearch=installed install:object storage/minio=installed install:web serve | 1, 0.35, inspect:web server=info inspect:database=info install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:object storage/minio=installed inspect:cache=info inspect:auth service=info install:web server/apache=installed inspect:message queue=info install:database |
| 7 | order history | 1, 0.39, install:message queue/rabbitmq=dependency inspect:database=info inspect:message queue=info inspect:auth service=info install:message queue/rabbitmq=dependency install:tls certificate/self-signed=installed install:database/mysql=installed install:message queue/rabbitmq=dependency install:message queu | 0, 0.10, inspect:auth service=info inspect:search index=info inspect:database=info inspect:cache=info inspect:message queue=info inspect:auth service=info install:web server/nginx=dependency install:auth service/ldap=dependency install:auth service/ldap=dependency install:database/sqlite=dependency install:d |
