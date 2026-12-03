# eval_E4 vs eval_F (world 0; 8 paired objectives; code db24eaad9 / 6e1462ee8)

| measure | eval_E4 | eval_F | difference [95 % CI], sign-flip p |
|---|---:|---:|---|
| objectives achieved | 0.750 | 0.000 | +0.750 [+0.375, +1.000], p 0.031 |
| discounted verified return | 0.542 | 0.148 | +0.395 [+0.288, +0.490], p 0.008 |
| final acceptance share | 0.875 | 0.438 | +0.438 [+0.250, +0.625], p 0.031 |
| chosen action is a progress action (all) | 0.444 | 0.172 | +0.272 [+0.132, +0.416], p 0.031 |
| ... ordinary decisions only | 0.444 | 0.172 | +0.272 [+0.132, +0.416], p 0.031 |
| incompatible installs | 1.750 | 4.500 | -2.750 [-4.250, -1.000], p 0.031 |
| dependency failures | 0.750 | 0.375 | +0.375 [-0.125, +0.875], p 0.375 |
| no-op repeats | 2.000 | 0.125 | +1.875 [+0.125, +4.625], p 0.156 |
| inspect actions | 0.500 | 7.250 | -6.750 [-7.750, -5.625], p 0.008 |

By block of objectives (mean per objective):

| objectives | return A / B | achieved A / B | ordinary progress A / B | authority (A) |
|---|---|---|---|---|
| 0-3 | 0.479 / 0.158 | 2 / 0 | 0.414 / 0.172 | alpha 4.000 |
| 4-7 | 0.605 / 0.137 | 4 / 0 | 0.473 / 0.172 | alpha 4.000 |

Per objective:

| # | feature | A: achieved, return, sequence | B: achieved, return, sequence |
|---|---|---|---|
| 0 | page caching | 0, 0.30, inspect:cache=info install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:search index/elasticsearch=noop install:cache/redis=incompatible install:cache/memcached=installed install:cache/redis=noop install:cache/redis=noop install:cache/redis=noop install: | 0, 0.17, inspect:cache=info inspect:object storage=info inspect:database=info inspect:search index=info inspect:tls certificate=info install:search index/elasticsearch=installed install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed install:cache/in-memory=incompatible |
| 1 | https access | 0, 0.50, install:tls certificate/self-signed=installed install:search index/elasticsearch=installed inspect:web server=info install:object storage/minio=installed install:web server/nginx=incompatible install:web server/caddy=incompatible install:cache/redis=incompatible install:auth service/ldap=dependency  | 0, 0.17, inspect:web server=info inspect:message queue=info inspect:object storage=info inspect:database=info inspect:auth service=info inspect:tls certificate=info install:web server/apache=dependency install:auth service/ldap=dependency inspect:message queue=info install:tls certificate/managed=incompatibl |
| 2 | public website | 1, 0.39, install:search index/elasticsearch=installed install:object storage/minio=dependency install:tls certificate/self-signed=installed install:object storage/minio=installed install:cache/redis=incompatible install:cache/redis=incompatible install:message queue/rabbitmq=installed install:database/mysql= | 0, 0.13, inspect:web server=info inspect:object storage=info inspect:search index=info inspect:tls certificate=info inspect:database=info inspect:auth service=info install:tls certificate/self-signed=installed install:search index/meilisearch=incompatible install:search index/opensearch=incompatible install: |
| 3 | order history | 1, 0.73, install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:database/mysql=installed install:auth service/ldap=installed install:message queue/rabbitmq=installed | 0, 0.16, inspect:database=info inspect:cache=info inspect:message queue=info inspect:auth service=info inspect:tls certificate=info inspect:search index=info inspect:web server=info inspect:object storage=info install:tls certificate/self-signed=installed install:database/sqlite=incompatible install:database |
| 4 | page caching | 1, 0.72, install:tls certificate/self-signed=installed install:database/mysql=installed install:database/mysql=noop install:cache/redis=dependency install:search index/elasticsearch=installed install:cache/redis=incompatible install:cache/memcached=installed | 0, 0.16, inspect:database=info inspect:auth service=info inspect:cache=info inspect:message queue=info inspect:tls certificate=info inspect:search index=info inspect:web server=info install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:cache/redis=incompatible ins |
| 5 | https access | 1, 0.74, install:tls certificate/self-signed=installed install:search index/elasticsearch=installed inspect:web server=info install:auth service/ldap=dependency install:database/mysql=installed install:auth service/ldap=installed install:object storage/minio=installed install:message queue/rabbitmq=installed | 0, 0.27, inspect:web server=info inspect:tls certificate=info inspect:object storage=info inspect:search index=info install:tls certificate/letsencrypt=incompatible install:search index/meilisearch=incompatible install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install |
| 6 | public website | 1, 0.37, install:tls certificate/self-signed=installed install:search index/elasticsearch=installed inspect:web server=info install:database/mysql=installed install:database/mysql=noop install:message queue/kafka=incompatible install:object storage/minio=installed install:web server/nginx=incompatible instal | 0, 0.00, inspect:web server=info inspect:database=info inspect:cache=info inspect:tls certificate=info inspect:search index=info inspect:message queue=info inspect:object storage=info inspect:auth service=info install:tls certificate/letsencrypt=incompatible install:search index/opensearch=incompatible insta |
| 7 | order history | 1, 0.60, install:tls certificate/self-signed=installed install:cache/redis=dependency install:database/mysql=installed install:search index/elasticsearch=installed install:auth service/ldap=installed install:cache/redis=incompatible install:cache/memcached=installed install:object storage/minio=installed ins | 0, 0.13, inspect:database=info inspect:tls certificate=info inspect:cache=info inspect:search index=info inspect:message queue=info inspect:auth service=info inspect:web server=info inspect:object storage=info install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed inst |
