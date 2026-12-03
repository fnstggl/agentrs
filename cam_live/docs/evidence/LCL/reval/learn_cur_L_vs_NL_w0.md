# learn_L vs learn_NL (world 0; 8 paired objectives; code 9f624669e / db24eaad9)

| measure | learn_L | learn_NL | difference [95 % CI], sign-flip p |
|---|---:|---:|---|
| objectives achieved | 0.625 | 0.250 | +0.375 [+0.125, +0.750], p 0.250 |
| discounted verified return | 0.346 | 0.260 | +0.086 [+0.004, +0.164], p 0.109 |
| final acceptance share | 0.812 | 0.562 | +0.250 [+0.062, +0.438], p 0.125 |
| chosen action is a progress action (all) | 0.277 | 0.178 | +0.099 [+0.029, +0.173], p 0.062 |
| ... ordinary decisions only | 0.256 | 0.246 | +0.010 [-0.069, +0.114], p 0.898 |
| ... experiments only | 0.305 | 0.092 | +0.213 [+0.105, +0.299], p 0.031 |
| incompatible installs | 3.000 | 4.875 | -1.875 [-3.750, -0.125], p 0.125 |
| dependency failures | 1.500 | 2.375 | -0.875 [-1.875, +0.250], p 0.250 |
| no-op repeats | 0.750 | 0.500 | +0.250 [+0.000, +0.625], p 0.500 |
| inspect actions | 4.250 | 4.375 | -0.125 [-2.750, +2.250], p 1.000 |

By block of objectives (mean per objective):

| objectives | return A / B | achieved A / B | ordinary progress A / B | authority (A) |
|---|---|---|---|---|
| 0-3 | 0.293 / 0.241 | 2 / 1 | 0.168 / 0.241 | alpha 0.514 |
| 4-7 | 0.398 / 0.278 | 3 / 1 | 0.344 / 0.252 | alpha 2.052 |

Per objective:

| # | feature | A: achieved, return, sequence | B: achieved, return, sequence |
|---|---|---|---|
| 0 | user login | 1, 0.45, inspect:auth service=info inspect:database=info inspect:tls certificate=info inspect:web server=info inspect:cache=info install:tls certificate/self-signed=installed install:database/sqlite=incompatible install:database/postgres=incompatible install:database/mysql=installed install:auth service/jwt= | 1, 0.56, inspect:auth service=info inspect:database=info inspect:tls certificate=info install:tls certificate/self-signed=installed install:database/postgres=incompatible install:database/mysql=installed install:auth service/jwt=incompatible install:auth service/oauth=incompatible install:search index/meilis |
| 1 | full-text search | 1, 0.49, inspect:search index=info install:search index/opensearch=incompatible install:message queue/nats=dependency install:search index/elasticsearch=installed inspect:database=info inspect:web server=info install:message queue/nats=incompatible inspect:cache=info inspect:auth service=info install:search  | 0, 0.27, inspect:search index=info install:cache/redis=dependency install:auth service/jwt=dependency inspect:database=info inspect:cache=info install:search index/opensearch=incompatible install:search index/elasticsearch=installed inspect:tls certificate=info install:tls certificate/self-signed=installed i |
| 2 | file uploads | 0, 0.11, inspect:object storage=info inspect:tls certificate=info inspect:database=info inspect:cache=info inspect:web server=info inspect:search index=info install:database/postgres=dependency inspect:message queue=info install:search index/opensearch=incompatible install:tls certificate/letsencrypt=incompa | 0, 0.00, inspect:object storage=info inspect:web server=info install:search index/opensearch=incompatible inspect:search index=info inspect:cache=info install:web server/nginx=dependency inspect:tls certificate=info install:tls certificate/self-signed=installed install:cache/redis=dependency inspect:message  |
| 3 | background jobs | 0, 0.11, inspect:auth service=info inspect:database=info inspect:tls certificate=info install:database/mysql=dependency inspect:cache=info install:tls certificate/self-signed=installed install:object storage/s3=dependency install:database/mysql=installed install:cache/in-memory=dependency inspect:message que | 0, 0.14, install:message queue/kafka=dependency install:database/sqlite=dependency install:database/postgres=dependency inspect:tls certificate=info install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed install:database/postgres=incompatible install:database/sqlite=in |
| 4 | user login | 1, 0.60, install:database/mysql=dependency inspect:auth service=info install:message queue/kafka=dependency install:tls certificate/self-signed=installed install:database/mysql=installed install:auth service/jwt=incompatible install:auth service/oauth=incompatible install:auth service/ldap=installed | 1, 0.43, install:auth service/oauth=dependency inspect:database=info inspect:tls certificate=info install:tls certificate/letsencrypt=incompatible install:tls certificate/self-signed=installed install:search index/opensearch=incompatible install:web server/apache=dependency install:database/postgres=incompat |
| 5 | full-text search | 0, 0.33, inspect:database=info install:search index/opensearch=incompatible install:tls certificate/self-signed=installed inspect:search index=info install:search index/elasticsearch=installed inspect:search index=info install:auth service/ldap=dependency install:cache/redis=incompatible install:message queu | 0, 0.36, inspect:search index=info install:database/sqlite=dependency inspect:tls certificate=info install:search index/elasticsearch=installed inspect:database=info inspect:cache=info install:tls certificate/letsencrypt=incompatible install:tls certificate/managed=incompatible install:tls certificate/self-s |
| 6 | file uploads | 1, 0.33, install:tls certificate/self-signed=installed inspect:object storage=info inspect:search index=info install:search index/elasticsearch=installed install:object storage/s3=incompatible install:database/postgres=incompatible install:database/mysql=installed install:message queue/rabbitmq=installed ins | 0, 0.22, install:object storage/s3=dependency install:tls certificate/letsencrypt=incompatible install:database/postgres=dependency install:tls certificate/self-signed=installed install:object storage/s3=dependency install:search index/elasticsearch=installed install:object storage/s3=incompatible install:ob |
| 7 | background jobs | 1, 0.33, inspect:search index=info install:tls certificate/self-signed=installed install:cache/redis=dependency install:database/sqlite=incompatible install:search index/meilisearch=incompatible install:database/mysql=installed install:search index/elasticsearch=installed install:auth service/jwt=incompatibl | 0, 0.10, inspect:message queue=info inspect:database=info inspect:tls certificate=info install:message queue/nats=dependency inspect:search index=info inspect:cache=info inspect:object storage=info install:object storage/local-disk=dependency install:search index/meilisearch=incompatible install:search index |
