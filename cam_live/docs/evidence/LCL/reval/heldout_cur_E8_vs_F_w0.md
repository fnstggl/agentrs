# eval_E8 vs eval_F (world 0; 8 paired objectives; code db24eaad9 / 6e1462ee8)

| measure | eval_E8 | eval_F | difference [95 % CI], sign-flip p |
|---|---:|---:|---|
| objectives achieved | 0.875 | 0.000 | +0.875 [+0.625, +1.000], p 0.016 |
| discounted verified return | 0.434 | 0.148 | +0.286 [+0.193, +0.371], p 0.008 |
| final acceptance share | 0.938 | 0.438 | +0.500 [+0.312, +0.688], p 0.016 |
| chosen action is a progress action (all) | 0.380 | 0.172 | +0.208 [+0.113, +0.314], p 0.016 |
| ... ordinary decisions only | 0.380 | 0.172 | +0.208 [+0.113, +0.314], p 0.016 |
| incompatible installs | 0.750 | 4.500 | -3.750 [-4.625, -2.875], p 0.008 |
| dependency failures | 4.000 | 0.375 | +3.625 [+2.000, +5.375], p 0.008 |
| no-op repeats | 1.250 | 0.125 | +1.125 [+0.250, +2.125], p 0.125 |
| inspect actions | 0.375 | 7.250 | -6.875 [-7.750, -5.750], p 0.008 |

By block of objectives (mean per objective):

| objectives | return A / B | achieved A / B | ordinary progress A / B | authority (A) |
|---|---|---|---|---|
| 0-3 | 0.438 / 0.158 | 4 / 0 | 0.328 / 0.172 | alpha 4.000 |
| 4-7 | 0.429 / 0.137 | 3 / 0 | 0.432 / 0.172 | alpha 4.000 |

Per objective:

| # | feature | A: achieved, return, sequence | B: achieved, return, sequence |
|---|---|---|---|
| 0 | page caching | 1, 0.53, install:database/mysql=dependency install:tls certificate/self-signed=installed install:database/mysql=installed install:search index/elasticsearch=installed install:search index/elasticsearch=noop inspect:cache=info install:auth service/ldap=installed install:auth service/ldap=noop install:object s | 0, 0.17, inspect:cache=info inspect:object storage=info inspect:database=info inspect:search index=info inspect:tls certificate=info install:search index/elasticsearch=installed install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed install:cache/in-memory=incompatible |
| 1 | https access | 1, 0.47, install:object storage/minio=dependency install:object storage/minio=dependency install:object storage/minio=dependency install:object storage/minio=dependency install:tls certificate/self-signed=installed install:tls certificate/self-signed=noop install:object storage/minio=dependency install:searc | 0, 0.17, inspect:web server=info inspect:message queue=info inspect:object storage=info inspect:database=info inspect:auth service=info inspect:tls certificate=info install:web server/apache=dependency install:auth service/ldap=dependency inspect:message queue=info install:tls certificate/managed=incompatibl |
| 2 | public website | 1, 0.36, install:search index/elasticsearch=installed install:object storage/minio=dependency install:object storage/minio=dependency install:tls certificate/self-signed=installed install:object storage/minio=installed install:object storage/minio=noop install:auth service/ldap=dependency install:database/my | 0, 0.13, inspect:web server=info inspect:object storage=info inspect:search index=info inspect:tls certificate=info inspect:database=info inspect:auth service=info install:tls certificate/self-signed=installed install:search index/meilisearch=incompatible install:search index/opensearch=incompatible install: |
| 3 | order history | 1, 0.40, install:object storage/minio=dependency install:object storage/minio=dependency install:database/mysql=dependency install:object storage/minio=dependency install:database/mysql=dependency install:database/mysql=dependency install:tls certificate/self-signed=installed install:database/mysql=installed | 0, 0.16, inspect:database=info inspect:cache=info inspect:message queue=info inspect:auth service=info inspect:tls certificate=info inspect:search index=info inspect:web server=info inspect:object storage=info install:tls certificate/self-signed=installed install:database/sqlite=incompatible install:database |
| 4 | page caching | 0, 0.17, install:object storage/minio=dependency install:object storage/minio=dependency install:object storage/minio=dependency install:database/mysql=dependency install:object storage/minio=dependency install:message queue/rabbitmq=dependency install:object storage/minio=dependency install:object storage/m | 0, 0.16, inspect:database=info inspect:auth service=info inspect:cache=info inspect:message queue=info inspect:tls certificate=info inspect:search index=info inspect:web server=info install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install:cache/redis=incompatible ins |
| 5 | https access | 1, 0.62, install:object storage/minio=dependency install:object storage/minio=dependency install:object storage/minio=dependency install:search index/elasticsearch=installed install:message queue/rabbitmq=installed install:tls certificate/self-signed=installed | 0, 0.27, inspect:web server=info inspect:tls certificate=info inspect:object storage=info inspect:search index=info install:tls certificate/letsencrypt=incompatible install:search index/meilisearch=incompatible install:tls certificate/self-signed=installed install:search index/elasticsearch=installed install |
| 6 | public website | 1, 0.30, install:database/mysql=dependency install:object storage/minio=dependency install:tls certificate/self-signed=installed install:database/mysql=installed install:search index/elasticsearch=installed install:object storage/minio=installed install:object storage/minio=noop install:message queue/rabbitm | 0, 0.00, inspect:web server=info inspect:database=info inspect:cache=info inspect:tls certificate=info inspect:search index=info inspect:message queue=info inspect:object storage=info inspect:auth service=info install:tls certificate/letsencrypt=incompatible install:search index/opensearch=incompatible insta |
| 7 | order history | 1, 0.62, install:tls certificate/self-signed=installed install:message queue/rabbitmq=dependency install:object storage/minio=dependency install:search index/elasticsearch=installed install:message queue/rabbitmq=installed install:database/mysql=installed | 0, 0.13, inspect:database=info inspect:tls certificate=info inspect:cache=info inspect:search index=info inspect:message queue=info inspect:auth service=info inspect:web server=info inspect:object storage=info install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed inst |
